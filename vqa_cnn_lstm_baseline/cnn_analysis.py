"""
Analisis & gambar untuk laporan baseline CNN+LSTM (satu varian) — gaya ilmiah (serif, abu-abu).

Keluaran (cache/<varian>/report/ dan runs/<varian>_seed42/):
  report_data.json            semua angka untuk laporan (3 sistem, per tipe, per jalur, uji statistik, waktu)
  fig_per_type_A.png          Jalur A per tipe: MangoVQA vs YOLO+LSTM vs CNN+LSTM
  fig_per_type_BC.png         Jalur B & C per tipe
  fig_kurva_latih.png         kurva pelatihan (loss latih/val seed 42; akurasi & F1 val 5 seed)
  fig_cm_object_grade.png     confusion matrix grade per mangga, 3 sistem
  fig_cm_count_total.png      confusion matrix jumlah mangga, 3 sistem
  runs/<varian>_seed42/       keluaran ala YOLO: args.yaml, results.csv/png, weights/best.pt,
                              confusion_matrix(_normalized).png, P/R/F1/PR_curve.png, val_batch0_pred.jpg

Jalankan:  python cnn_analysis.py --variant resnet50_frozen
"""
import argparse
import csv
import json
import os
import random
import shutil
import statistics
import time
from collections import defaultdict

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import binomtest
from torch.utils.data import DataLoader

import cnn_cfg as C
from cnn_cfg import B
from build_vocab import load as load_vocab
from evaluate import Acc, metric_val
from cnn_data_model import CNNLSTM, CNNVQADataset, collate
from cnn_train import ckpt_path

plt.rcParams.update({"font.family": "Times New Roman", "mathtext.fontset": "stix"})
BLACK, DARK, MID, LIGHT = "#000000", "#404040", "#8c8c8c", "#d9d9d9"
SYS = [("MangoVQA (template)", "o", BLACK, 70), ("YOLO+LSTM", "s", MID, 38), ("CNN+LSTM (ResNet-50)", "^", "#1f5fa8", 44)]


def load(p):
    return json.load(open(p, encoding="utf-8"))


def correct(g, a):
    if g["answer_type"] == "open_ended":
        return (a[0].strip() if a else "") == str(g["answers"][0]).strip()
    return set(a) == set(g["answers"])


def type_score(qas, preds):
    acc = Acc()
    for q in qas:
        a = preds[q["question_id"]]
        (acc.add_open if q["answer_type"] == "open_ended" else acc.add_multi)(a, q["answers"])
    return metric_val(acc.report())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="resnet50_frozen", choices=list(C.VARIANTS))
    V = ap.parse_args().variant
    CD = C.cache_dir(V)
    RD = os.path.join(CD, "report"); os.makedirs(RD, exist_ok=True)
    RUN = os.path.join(C.RUNS_ROOT, f"{V}_seed42"); os.makedirs(os.path.join(RUN, "weights"), exist_ok=True)

    gold_l = load(B.gold_path("test")); gold = {g["question_id"]: g for g in gold_l}
    tmpl = load(os.path.join(B.DATA_VQA, "eval_results_test_id.json"))
    yolo_s = load(os.path.join(B.CACHE_DIR, "baseline_eval_test_id_seeds.json"))
    cnn_s = load(os.path.join(CD, "eval_test_seeds.json"))
    cnn_42 = load(os.path.join(CD, "eval_test_seed42.json"))
    T = {int(k): v for k, v in load(os.path.join(B.CACHE_DIR, "template_pred_test_id.json")).items()}
    Y = {int(k): v for k, v in load(os.path.join(B.CACHE_DIR, "baseline_pred_test_id.json")).items()}
    Cp = {int(k): v for k, v in load(os.path.join(CD, "pred_test.json")).items()}
    logs = [load(os.path.join(CD, f"trainlog_seed{s}.json")) for s in C.SEEDS]

    # ---------------- per tipe & agregat ----------------
    types = []
    for qt, t in tmpl["per_question_type"].items():
        types.append({"qt": qt, "track": B.track_of(qt), "level": B.level_of(qt), "atype": t["answer_type"],
                      "n": t["n"], "t": metric_val(t), "y": yolo_s["per_question_type"][qt]["mean"],
                      "y_sd": yolo_s["per_question_type"][qt]["sd"],
                      "c": cnn_s["per_question_type"][qt]["mean"], "c_sd": cnn_s["per_question_type"][qt]["sd"]})
    types.sort(key=lambda r: (r["track"], -r["t"], r["qt"]))
    agg = []
    for tr in ("A", "B", "C"):
        for lv in ("global", "local"):
            for at in ("open_ended", "multi_label"):
                t = tmpl["aggregate"].get(f"Jalur_{tr}", {}).get(lv, {}).get(at)
                if not t:
                    continue
                k = f"Jalur_{tr}/{lv}/{at}"
                agg.append({"track": tr, "level": lv, "atype": at, "n": t["n"], "t": metric_val(t),
                            "y": yolo_s["aggregate"][k]["mean"], "y_sd": yolo_s["aggregate"][k]["sd"],
                            "c": cnn_s["aggregate"][k]["mean"], "c_sd": cnn_s["aggregate"][k]["sd"],
                            "c42": cnn_42["aggregate"][f"Jalur_{tr}"][lv][at]})
    macro = {}
    for name, sel in (("A", lambda r: r["track"] == "A"), ("B", lambda r: r["track"] == "B"),
                      ("C", lambda r: r["track"] == "C"), ("ALL", lambda r: True)):
        rows = [r for r in types if sel(r)]
        macro[name] = {"n_types": len(rows), "t": round(statistics.mean(r["t"] for r in rows), 4),
                       "y": round(statistics.mean(r["y"] for r in rows), 4),
                       "c": round(statistics.mean(r["c"] for r in rows), 4)}
    macro["A"]["c_sd"] = cnn_s["macro"]["Jalur A (15 tipe)"]["sd"]
    macro["ALL"]["c_sd"] = cnn_s["macro"]["Semua (22 tipe)"]["sd"]

    # ---------------- uji statistik ----------------
    def mcn(pa, pb, sel):
        b = c = both = none = 0
        for g in gold_l:
            if not sel(g):
                continue
            x, y = correct(g, pa[g["question_id"]]), correct(g, pb[g["question_id"]])
            both += x and y; none += (not x) and (not y); b += x and not y; c += y and not x
        return {"keduanya_benar": both, "keduanya_salah": none, "hanya_pembanding": b, "hanya_cnn": c,
                "p": binomtest(b, b + c, 0.5).pvalue if b + c else 1.0}
    sels = {"Semua (22 tipe)": lambda g: True, "Jalur A": lambda g: B.track_of(g["question_type"]) == "A",
            "Jalur B": lambda g: B.track_of(g["question_type"]) == "B",
            "Jalur C": lambda g: B.track_of(g["question_type"]) == "C"}
    mc = {"vs MangoVQA": {k: mcn(T, Cp, s) for k, s in sels.items()},
          "vs YOLO+LSTM": {k: mcn(Y, Cp, s) for k, s in sels.items()}}
    mc_type = {qt: mcn(T, Cp, lambda g, q=qt: g["question_type"] == q) for qt in tmpl["per_question_type"]}
    by_img = defaultdict(list)
    for g in gold_l:
        by_img[g["image"]].append(g)
    imgs = sorted(by_img); rng = random.Random(42)

    def mdiff(sample, other, track):
        per = defaultdict(list)
        for im in sample:
            for g in by_img[im]:
                if track is None or B.track_of(g["question_type"]) == track:
                    per[g["question_type"]].append(g)
        return statistics.mean(type_score(q, other) for q in per.values()) - \
            statistics.mean(type_score(q, Cp) for q in per.values())
    boot = {}
    for oname, other in (("MangoVQA − CNN+LSTM", T), ("YOLO+LSTM − CNN+LSTM", Y)):
        for tr in (None, "A"):
            obs = mdiff(imgs, other, tr)
            ds = sorted(mdiff([rng.choice(imgs) for _ in imgs], other, tr) for _ in range(2000))
            boot[f"{oname} | {'Semua (22 tipe)' if tr is None else 'Jalur A'}"] = {
                "diff": round(obs, 4), "ci95": [round(ds[50], 4), round(ds[1949], 4)]}

    # ---------------- waktu inferensi kepala LSTM ----------------
    v = load_vocab()
    ck = torch.load(ckpt_path(V, C.SEED), map_location="cpu")
    model = CNNLSTM(ck["n_words"], ck["n_oe"], ck["n_ml"], ck["visual_dim"]); model.load_state_dict(ck["state"]); model.eval()
    ds_test = CNNVQADataset("test", V)
    with torch.no_grad():
        t0 = time.perf_counter()
        for b in DataLoader(ds_test, batch_size=1, collate_fn=collate):
            model(b["q_idx"], b["q_len"], b["visual"])
        ms_q = (time.perf_counter() - t0) * 1000 / len(ds_test)
    n_params = logs[0]["n_params"]

    # ---------------- gambar: per tipe ----------------
    def dot(rows, name, title):
        rows = rows[::-1]
        fig, ax = plt.subplots(figsize=(7.4, 0.36 * len(rows) + 1.3), dpi=220)
        for i, r in enumerate(rows):
            lo, hi = min(r["t"], r["y"], r["c"]), max(r["t"], r["y"], r["c"])
            ax.plot([lo, hi], [i, i], color=LIGHT, lw=2, zorder=1)
        for (lab, mk, col, sz), key in zip(SYS, ("t", "y", "c")):
            ax.scatter([r[key] for r in rows], range(len(rows)), marker=mk, s=sz, color=col, zorder=3,
                       label=lab, edgecolor="white", linewidth=0.8)
        ax.set_yticks(range(len(rows))); ax.set_yticklabels([r["qt"] for r in rows], fontsize=8.5)
        ax.set_xlabel("Skor test (akurasi untuk jawaban tunggal, F1 untuk jawaban jamak)", fontsize=8.5)
        ax.set_title(title, fontsize=10); ax.grid(axis="x", color="#eeeeee"); ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.legend(fontsize=7.8, loc="lower left", frameon=False)
        ax.set_xlim(0.5, 1.02)
        fig.tight_layout(); fig.savefig(os.path.join(RD, name), facecolor="white"); plt.close(fig)
    dot([r for r in types if r["track"] == "A"], "fig_per_type_A.png", "Jalur A (grade) per tipe soal — split test")
    dot([r for r in types if r["track"] != "A"], "fig_per_type_BC.png", "Jalur B (warna) & C (komposit) per tipe soal — split test")

    # ---------------- gambar: kurva latih ----------------
    H = logs[0]["history"]; ep = [h["epoch"] for h in H]
    fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.1), dpi=220)
    axs[0].plot(ep, [h["loss"] for h in H], color=BLACK, lw=1.2, label="loss latih")
    axs[0].plot(ep, [h["val_loss"] for h in H], color=BLACK, lw=1.2, ls="--", label="loss validasi")
    axs[0].axvline(logs[0]["best_epoch"], color=MID, ls=":", lw=0.9)
    axs[0].set_title("(a) Loss (seed 42)", fontsize=10); axs[0].legend(frameon=False, fontsize=8)
    for k, (key, ttl) in enumerate((("val_oe_acc", "(b) Akurasi val (jawaban tunggal)"),
                                    ("val_ml_f1", "(c) F1 val (jawaban jamak)"))):
        for lg, ls in zip(logs, ["-", "--", "-.", ":", (0, (5, 1))]):
            hh = lg["history"]
            axs[k + 1].plot([h["epoch"] for h in hh], [h[key] for h in hh], color=BLACK if lg["seed"] == 42 else DARK,
                            lw=1.0, ls=ls, label=f"seed {lg['seed']}")
        axs[k + 1].set_title(ttl, fontsize=10)
    axs[2].legend(frameon=False, fontsize=7.5, loc="lower right")
    for a in axs:
        a.set_xlabel("Epoch"); a.tick_params(labelsize=8.5)
        a.spines["top"].set_visible(False); a.spines["right"].set_visible(False)
    fig.tight_layout(); fig.savefig(os.path.join(RD, "fig_kurva_latih.png"), facecolor="white"); plt.close(fig)

    # ---------------- gambar: confusion matrix 3 sistem ----------------
    def cm3(qtype, labels, mapf, name, title, xlab):
        fig, axs = plt.subplots(1, 3, figsize=(12.5, 4.1), dpi=220)
        idx = {l: i for i, l in enumerate(labels)}
        for ax, (lab, P) in zip(axs, (("(a) MangoVQA", T), ("(b) YOLO+LSTM", Y), ("(c) CNN+LSTM", Cp))):
            M = np.zeros((len(labels), len(labels)), int); ok = n = 0
            for g in gold_l:
                if g["question_type"] != qtype:
                    continue
                gv = g["answers"][0]; pv = P[g["question_id"]][0] if P[g["question_id"]] else None
                M[idx[mapf(gv)], idx.get(mapf(pv), len(labels) - 1)] += 1
                ok += pv == gv; n += 1
            ax.imshow(M, cmap="Greys", vmin=0, vmax=max(M.max(), 1) * 1.25)
            for i in range(len(labels)):
                for j in range(len(labels)):
                    if M[i, j]:
                        ax.text(j, i, M[i, j], ha="center", va="center", fontsize=8.5,
                                color="white" if M[i, j] > M.max() * 0.6 else "black")
            ax.set_xticks(range(len(labels))); ax.set_yticks(range(len(labels)))
            ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=8); ax.set_yticklabels(labels, fontsize=8)
            ax.set_xlabel(xlab, fontsize=9); ax.set_ylabel("Gold", fontsize=9)
            ax.set_title(f"{lab}\nakurasi (nilai persis) = {ok / n:.3f}".replace(".", ","), fontsize=9.5)
        fig.suptitle(title, fontsize=10.5, y=1.02); fig.tight_layout()
        fig.savefig(os.path.join(RD, name), facecolor="white", bbox_inches="tight"); plt.close(fig)
    grades = ["Extra Class", "Class 1", "Class 2", "Reject", "(tak terdeteksi / lain)"]
    cm3("object_grade", grades, lambda a: a if a in grades[:4] else grades[-1], "fig_cm_object_grade.png",
        "Confusion matrix grade per mangga (object_grade, n = 85)", "Prediksi")

    def bucket(a):
        try:
            k = int(a)
        except (TypeError, ValueError):
            return "lain"
        return str(k) if k <= 3 else ("4-10" if k <= 10 else ">10")
    cm3("count_total", ["1", "2", "3", "4-10", ">10", "lain"], bucket, "fig_cm_count_total.png",
        "Confusion matrix jumlah mangga (count_total, n = 71; sel dikelompokkan)", "Prediksi jumlah")

    # ---------------- runs ala YOLO ----------------
    shutil.copy(ckpt_path(V, C.SEED), os.path.join(RUN, "weights", "best.pt"))
    with open(os.path.join(RUN, "args.yaml"), "w", encoding="utf-8") as fh:
        for k, val in {"task": "vqa", "model": f"CNN+LSTM ({V})", "backbone": C.VARIANTS[V]["arch"],
                       "backbone_weights": "ImageNet-1K (torchvision IMAGENET1K_V1)",
                       "backbone_frozen": not C.VARIANTS[V]["finetune"], "img_size": C.IMG_SIZE,
                       "crop_source": "gold bounding box (soal lokal)", "visual_dim": ck["visual_dim"],
                       "epochs": C.EPOCHS, "patience": C.PATIENCE, "batch": C.BATCH_SIZE, "lr0": C.LR,
                       "weight_decay": C.WEIGHT_DECAY, "dropout": C.DROPOUT, "fusion": "concat_mul",
                       "seed": 42, "n_params_trainable": n_params, "best_epoch": logs[0]["best_epoch"],
                       "epochs_run": logs[0]["epochs_run"], "train_seconds": logs[0]["train_seconds"]}.items():
            fh.write(f"{k}: {val}\n")
    with open(os.path.join(RUN, "results.csv"), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["epoch", "train/loss", "val/loss", "val/oe_acc", "val/ml_f1", "val/score"])
        for h in H:
            w.writerow([h["epoch"], h["loss"], h["val_loss"], h["val_oe_acc"], h["val_ml_f1"],
                        round((h["val_oe_acc"] + h["val_ml_f1"]) / 2, 4)])
    fig, axs = plt.subplots(1, 5, figsize=(15, 2.8), dpi=200)
    sc = [(h["val_oe_acc"] + h["val_ml_f1"]) / 2 for h in H]
    for ax, (vals, ttl) in zip(axs, ((([h["loss"] for h in H]), "train/loss"), ([h["val_loss"] for h in H], "val/loss"),
                                     ([h["val_oe_acc"] for h in H], "val/oe_acc (akurasi tunggal)"),
                                     ([h["val_ml_f1"] for h in H], "val/ml_f1 (F1 jamak)"), (sc, "val/score (pemilihan)"))):
        ax.plot(ep, vals, marker=".", color="#1f5fa8", lw=1.1, ms=3.5)
        ax.set_title(ttl, fontsize=10); ax.tick_params(labelsize=8)
    axs[-1].axvline(logs[0]["best_epoch"], color="gray", ls="--", lw=0.8)
    fig.tight_layout(); fig.savefig(os.path.join(RUN, "results.png")); plt.close(fig)
    # confusion matrix kepala tunggal + kurva kepala jamak
    oe_inv = {i: a for a, i in v["oe2idx"].items()}
    pairs, P_ml, T_ml, fam_of = [], [], [], {}
    with torch.no_grad():
        for b in DataLoader(ds_test, batch_size=256, collate_fn=collate):
            lo, lm = model(b["q_idx"], b["q_len"], b["visual"])
            for i, qid in enumerate(b["qid"]):
                g = gold[qid]
                if B.head_of(g["question_type"]) == "oe":
                    pairs.append((str(g["answer"]), oe_inv[int(lo[i].argmax())]))
                else:
                    P_ml.append(torch.sigmoid(lm[i]).numpy()); T_ml.append(b["t_ml"][i].numpy())
    labs = sorted({a for p in pairs for a in p}, key=lambda a: (0, int(a)) if a.isdigit() else (1, a))
    ix = {l: i for i, l in enumerate(labs)}
    M = np.zeros((len(labs), len(labs)))
    for g_, p_ in pairs:
        M[ix[p_], ix[g_]] += 1
    for norm in (False, True):
        A = M / np.maximum(M.sum(0, keepdims=True), 1) if norm else M
        fig, ax = plt.subplots(figsize=(10.5, 9), dpi=200)
        im = ax.imshow(A, cmap="Blues", vmin=0, vmax=1 if norm else A.max())
        for i in range(len(labs)):
            for j in range(len(labs)):
                if A[i, j] > (0.005 if norm else 0):
                    ax.text(j, i, f"{A[i, j]:.2f}" if norm else int(A[i, j]), ha="center", va="center", fontsize=6.2,
                            color="white" if A[i, j] > (0.5 if norm else A.max() / 2) else "black")
        ax.set_xticks(range(len(labs))); ax.set_yticks(range(len(labs)))
        ax.set_xticklabels(labs, rotation=90, fontsize=7.5); ax.set_yticklabels(labs, fontsize=7.5)
        ax.set_xlabel("Gold (True)"); ax.set_ylabel("Prediksi (Predicted)")
        ax.set_title("Confusion Matrix" + (" Normalized" if norm else "") + " — kepala tunggal CNN+LSTM, split test",
                     fontsize=10.5)
        fig.colorbar(im, fraction=0.04); fig.tight_layout()
        fig.savefig(os.path.join(RUN, "confusion_matrix_normalized.png" if norm else "confusion_matrix.png"))
        plt.close(fig)
    P_ml, T_ml = np.array(P_ml), np.array(T_ml)
    ml_inv = {i: a for a, i in v["ml2idx"].items()}
    gset = {"Extra Class", "Class 1", "Class 2", "Reject", "Tidak ada"}
    fam = {j: ("grade" if l in gset else "Label:N (rincian jumlah)" if ":" in l and l.split(":")[1].isdigit()
               else "Grade:Warna (komposit)" if ":" in l else "warna") for j, l in ml_inv.items()}
    ths = np.linspace(0, 1, 101); res = {}
    for gname in ("grade", "warna", "Label:N (rincian jumlah)", "Grade:Warna (komposit)", "semua label"):
        cols = [j for j in fam if gname == "semua label" or fam[j] == gname]
        p, t = P_ml[:, cols], T_ml[:, cols]
        pr, rc, f1 = [], [], []
        for th in ths:
            pd_ = p > th; tp = (pd_ & (t == 1)).sum(); fp = (pd_ & (t == 0)).sum(); fn = (~pd_ & (t == 1)).sum()
            a_ = tp / (tp + fp) if tp + fp else 1.0; b_ = tp / (tp + fn) if tp + fn else 0.0
            pr.append(a_); rc.append(b_); f1.append(2 * a_ * b_ / (a_ + b_) if a_ + b_ else 0)
        o = np.argsort(-p.ravel()); tt = t.ravel()[o]; tpc = np.cumsum(tt)
        prec = tpc / np.arange(1, len(tt) + 1); rec = tpc / max(tt.sum(), 1)
        ap_ = float(np.sum((rec[1:] - rec[:-1]) * prec[1:]) + rec[0] * prec[0])
        res[gname] = (pr, rc, f1, prec, rec, ap_)
    cols4 = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
    for fname, k, yl in (("P_curve.png", 0, "Precision"), ("R_curve.png", 1, "Recall"), ("F1_curve.png", 2, "F1")):
        fig, ax = plt.subplots(figsize=(6.4, 4.5), dpi=200)
        for (gname, c_) in zip(list(res)[:4], cols4):
            ax.plot(ths, res[gname][k], lw=1.1, color=c_, label=gname)
        ax.plot(ths, res["semua label"][k], lw=3, color="#1f5fa8", label="semua label")
        ax.set_xlabel("Ambang sigmoid"); ax.set_ylabel(yl); ax.set_ylim(0, 1.02); ax.grid(alpha=0.25)
        ax.set_title(f"{yl}-Confidence Curve — kepala jamak CNN+LSTM, test", fontsize=10); ax.legend(fontsize=7.5)
        fig.tight_layout(); fig.savefig(os.path.join(RUN, fname)); plt.close(fig)
    fig, ax = plt.subplots(figsize=(6.4, 4.5), dpi=200)
    for (gname, c_) in zip(list(res)[:4], cols4):
        ax.plot(res[gname][4], res[gname][3], lw=1.1, color=c_, label=f"{gname} AP {res[gname][5]:.3f}")
    ax.plot(res["semua label"][4], res["semua label"][3], lw=3, color="#1f5fa8",
            label=f"semua label AP {res['semua label'][5]:.3f}")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_ylim(0, 1.02); ax.grid(alpha=0.25)
    ax.set_title("Precision-Recall Curve — kepala jamak CNN+LSTM, test", fontsize=10); ax.legend(fontsize=7.5, loc="lower left")
    fig.tight_layout(); fig.savefig(os.path.join(RUN, "PR_curve.png")); plt.close(fig)
    ap_all = {g: round(res[g][5], 4) for g in res}
    # contoh prediksi (4 citra, sama dengan laporan YOLO+LSTM)
    imgs4 = ["808b0360-reject_9.jpg", "50499d44-golek_kuning_2.jpg", "00467bb4-IMG_20210703_152313.jpg",
             "eb23bb85-reject_6.jpg"]
    want = ["count_total", "dominant", "which_colors", "grades_on_side"]
    fig, axs = plt.subplots(2, 2, figsize=(12, 13.5), dpi=160)
    for ax, im in zip(axs.ravel(), imgs4):
        ax.imshow(cv2.cvtColor(cv2.imread(os.path.join(B.IMAGES_DIR, "test", im)), cv2.COLOR_BGR2RGB)); ax.axis("off")
        lines = []
        for g in gold_l:
            if g["image"] == im and g["question_type"] in want and len(lines) < 4:
                p_ = Cp[g["question_id"]]
                lines.append(f"{'✓' if correct(g, p_) else '✗'} {g['question']}\n    gold: {', '.join(g['answers'])} | "
                             f"CNN+LSTM: {', '.join(p_)}")
        ax.set_title(im, fontsize=9)
        ax.text(0, -0.02, "\n".join(lines), transform=ax.transAxes, va="top", fontsize=7.8, family="DejaVu Sans")
    fig.suptitle("Contoh prediksi CNN+LSTM (ResNet-50) pada split test (✓ = benar, ✗ = salah)", fontsize=12,
                 family="DejaVu Sans")
    fig.tight_layout(h_pad=10, rect=(0, 0.04, 1, 0.98)); fig.savefig(os.path.join(RUN, "val_batch0_pred.jpg")); plt.close(fig)

    oe_acc = sum(a == b for a, b in pairs) / len(pairs)
    out = {"variant": V, "types": types, "agg": agg, "macro": macro, "mcnemar": mc, "mcnemar_type": mc_type,
           "bootstrap": boot, "logs": [{k: l[k] for k in ("seed", "best_epoch", "epochs_run", "best_val_score",
                                                           "train_seconds", "n_train", "n_val")} for l in logs],
           "n_params": n_params, "ms_per_question": round(ms_q, 3), "ap_multilabel": ap_all, "oe_acc_test": oe_acc,
           "val_loss_min": min(({"epoch": h["epoch"], "val_loss": h["val_loss"]} for h in H), key=lambda x: x["val_loss"]),
           "val_loss_best": H[logs[0]["best_epoch"] - 1]["val_loss"]}
    json.dump(out, open(os.path.join(RD, "report_data.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("OK", RD, RUN)
    print(json.dumps(macro, indent=1)); print(json.dumps(boot, indent=1, ensure_ascii=False))
    print("ms/soal", round(ms_q, 3), "| AP", ap_all, "| oe acc", round(oe_acc, 4))


if __name__ == "__main__":
    main()
