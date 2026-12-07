"""
Folder hasil pelatihan bergaya Ultralytics YOLO untuk baseline YOLO+LSTM (seed 42):

  runs/lstm_baseline_seed42/
    args.yaml                       setelan pelatihan
    results.csv / results.png       metrik per epoch (loss latih & val, akurasi & F1 val)
    weights/best.pt                 bobot terbaik (salinan cache/model.pt)
    confusion_matrix.png            kepala tunggal di TEST (jumlah)
    confusion_matrix_normalized.png kepala tunggal di TEST (dinormalisasi per gold)
    P_curve.png R_curve.png F1_curve.png PR_curve.png
                                    kepala jamak di TEST vs ambang sigmoid, per kelompok label
    labels.jpg                      distribusi data latih (tipe soal, jenis jawaban, jawaban)
    val_batch0_pred.jpg             contoh prediksi pada citra TEST (gold vs prediksi)
    per_type_test.csv               metrik per tipe soal di TEST (Template & LSTM)

Jalankan:  python make_runs.py
"""

import csv
import json
import os
import shutil
from collections import Counter

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

import cfg
from build_vocab import load as load_vocab
from dataset import VQADataset, collate
from model import VQALSTM

C = cfg.CACHE_DIR
R = os.path.join(cfg.HERE, "runs", "lstm_baseline_seed42")
os.makedirs(os.path.join(R, "weights"), exist_ok=True)
plt.rcParams.update({"font.family": "Times New Roman", "mathtext.fontset": "stix"})
BLUE = "#1f5fa8"


def smooth(y, f=0.1):
    nf = round(len(y) * f * 2) // 2 + 1
    p = np.ones(nf // 2)
    yp = np.concatenate((p * y[0], y, p * y[-1]), 0)
    return np.convolve(yp, np.ones(nf) / nf, mode="valid")


# ---------------------------------------------------------------------------
def write_args_results():
    rer = os.path.join(C, "rerun_valloss", "trainlog_seed42.json")
    log = json.load(open(rer if os.path.exists(rer) else os.path.join(C, "trainlog_seed42.json")))
    args = {"task": "vqa", "model": "YOLO+LSTM baseline", "detector": cfg.MODEL_YOLO,
            "data": cfg.DATA_VQA, "lang": cfg.LANG, "epochs": cfg.EPOCHS, "patience": cfg.PATIENCE,
            "batch": cfg.BATCH_SIZE, "optimizer": "Adam", "lr0": cfg.LR, "weight_decay": cfg.WEIGHT_DECAY,
            "dropout": cfg.DROPOUT, "emb_dim": cfg.EMB_DIM, "lstm_hid": cfg.LSTM_HID,
            "fusion": cfg.FUSION, "fusion_hid": cfg.FUSION_HID, "visual_dim": cfg.VISUAL_DIM,
            "ml_threshold": cfg.ML_THRESHOLD, "seed": 42, "device": log["device"],
            "yolo_conf": cfg.PRED_CONF, "yolo_imgsz": cfg.PRED_IMGSZ, "yolo_nms_iou": cfg.PRED_NMS_IOU,
            "n_params": log["n_params"], "best_epoch": log["best_epoch"], "epochs_run": log["epochs_run"],
            "train_seconds": log["train_seconds"]}
    with open(os.path.join(R, "args.yaml"), "w", encoding="utf-8") as fh:
        for k, v in args.items():
            fh.write(f"{k}: {v}\n")
    H = log["history"]
    has_vl = "val_loss" in H[0]
    with open(os.path.join(R, "results.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["epoch", "train/loss"] + (["val/loss"] if has_vl else [])
                   + ["val/oe_acc", "val/ml_f1", "val/score", "lr"])
        for h in H:
            w.writerow([h["epoch"], h["loss"]] + ([h["val_loss"]] if has_vl else [])
                       + [h["val_oe_acc"], h["val_ml_f1"], round((h["val_oe_acc"] + h["val_ml_f1"]) / 2, 4), cfg.LR])
    keys = [("loss", "train/loss")] + ([("val_loss", "val/loss")] if has_vl else []) + \
           [("val_oe_acc", "val/oe_acc (akurasi tunggal)"), ("val_ml_f1", "val/ml_f1 (F1 jamak)")]
    fig, axs = plt.subplots(1, len(keys) + 1, figsize=(3.0 * (len(keys) + 1), 2.8), dpi=200)
    ep = np.array([h["epoch"] for h in H])
    for ax, (k, t) in zip(axs, keys):
        y = np.array([h[k] for h in H])
        ax.plot(ep, y, marker=".", color=BLUE, lw=1.2, ms=4, label="hasil")
        ax.plot(ep, smooth(y), ":", color="#e07b00", lw=1.5, label="smooth")
        ax.set_title(t, fontsize=10); ax.tick_params(labelsize=8)
    sc = np.array([(h["val_oe_acc"] + h["val_ml_f1"]) / 2 for h in H])
    axs[-1].plot(ep, sc, marker=".", color=BLUE, lw=1.2, ms=4, label="hasil")
    axs[-1].plot(ep, smooth(sc), ":", color="#e07b00", lw=1.5, label="smooth")
    axs[-1].axvline(log["best_epoch"], color="gray", ls="--", lw=0.8)
    axs[-1].set_title("val/score (pemilihan model)", fontsize=10); axs[-1].tick_params(labelsize=8)
    axs[0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(R, "results.png")); plt.close(fig)
    return log


# ---------------------------------------------------------------------------
@torch.no_grad()
def test_outputs():
    v = load_vocab()
    ck = torch.load(os.path.join(C, "model.pt"), map_location="cpu")
    m = VQALSTM(ck["n_words"], ck["n_oe"], ck["n_ml"]); m.load_state_dict(ck["state"]); m.eval()
    shutil.copy(os.path.join(C, "model.pt"), os.path.join(R, "weights", "best.pt"))
    ds = VQADataset("test")
    gold = {g["question_id"]: g for g in json.load(open(cfg.gold_path("test"), encoding="utf-8"))}
    oe_inv = {i: a for a, i in v["oe2idx"].items()}
    oe_pairs, ml_prob, ml_tgt, ml_qt = [], [], [], []
    for b in DataLoader(ds, batch_size=256, collate_fn=collate):
        lo, lm = m(b["q_idx"], b["q_len"], b["visual"])
        pm = torch.sigmoid(lm)
        for i, qid in enumerate(b["qid"]):
            g = gold[qid]
            if cfg.head_of(g["question_type"]) == "oe":
                oe_pairs.append((str(g["answer"]), oe_inv[int(lo[i].argmax())]))
            else:
                ml_prob.append(pm[i].numpy()); ml_tgt.append(b["t_ml"][i].numpy()); ml_qt.append(g["question_type"])
    return v, oe_pairs, np.array(ml_prob), np.array(ml_tgt), ml_qt


def confusion(v, pairs):
    def key(a):
        return (0, int(a)) if a.isdigit() else (1, a)
    labels = sorted({g for g, _ in pairs} | {p for _, p in pairs}, key=key)
    idx = {l: i for i, l in enumerate(labels)}
    M = np.zeros((len(labels), len(labels)))
    for g, p in pairs:
        M[idx[p], idx[g]] += 1          # konvensi YOLO: baris = prediksi, kolom = gold
    for norm in (False, True):
        A = M / np.maximum(M.sum(0, keepdims=True), 1) if norm else M
        fig, ax = plt.subplots(figsize=(11, 9.5), dpi=200)
        im = ax.imshow(A, cmap="Blues", vmin=0, vmax=1 if norm else A.max())
        for i in range(len(labels)):
            for j in range(len(labels)):
                if A[i, j] > (0.005 if norm else 0):
                    ax.text(j, i, f"{A[i, j]:.2f}" if norm else f"{int(A[i, j])}", ha="center", va="center",
                            fontsize=6.3, color="white" if A[i, j] > (0.5 if norm else A.max() * 0.5) else "black")
        ax.set_xticks(range(len(labels))); ax.set_yticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=90, fontsize=7.5); ax.set_yticklabels(labels, fontsize=7.5)
        ax.set_xlabel("Gold (True)", fontsize=10); ax.set_ylabel("Prediksi (Predicted)", fontsize=10)
        ax.set_title("Confusion Matrix" + (" Normalized" if norm else "") +
                     " — kepala jawaban tunggal, split test", fontsize=11)
        fig.colorbar(im, fraction=0.04)
        fig.tight_layout()
        fig.savefig(os.path.join(R, "confusion_matrix_normalized.png" if norm else "confusion_matrix.png"))
        plt.close(fig)


def curves(v, P, T):
    ml_inv = {i: a for a, i in v["ml2idx"].items()}
    grades = {"Extra Class", "Class 1", "Class 2", "Reject"}
    fam = {}
    for j, lab in ml_inv.items():
        if lab in grades or lab == "Tidak ada":
            fam[j] = "grade"
        elif ":" in lab and lab.split(":")[1].isdigit():
            fam[j] = "Label:N (rincian jumlah)"
        elif ":" in lab:
            fam[j] = "Grade:Warna (komposit)"
        else:
            fam[j] = "warna"
    groups = ["grade", "warna", "Label:N (rincian jumlah)", "Grade:Warna (komposit)"]
    ths = np.linspace(0, 1, 101)
    res = {}
    for gname in groups + ["semua label"]:
        cols = [j for j in fam if gname == "semua label" or fam[j] == gname]
        p, t = P[:, cols], T[:, cols]
        pr, rc, f1 = [], [], []
        for th in ths:
            pred = p > th
            tp = (pred & (t == 1)).sum(); fp = (pred & (t == 0)).sum(); fn = (~pred & (t == 1)).sum()
            a = tp / (tp + fp) if tp + fp else 1.0; b_ = tp / (tp + fn) if tp + fn else 0.0
            pr.append(a); rc.append(b_); f1.append(2 * a * b_ / (a + b_) if a + b_ else 0)
        # AP (micro) dari kurva PR
        order = np.argsort(-p.ravel()); tt = t.ravel()[order]
        tpc = np.cumsum(tt); prec = tpc / np.arange(1, len(tt) + 1); rec = tpc / max(tt.sum(), 1)
        ap = float(np.sum((rec[1:] - rec[:-1]) * prec[1:]) + rec[0] * prec[0])
        res[gname] = (np.array(pr), np.array(rc), np.array(f1), prec, rec, ap)
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
    for name, k, ylab in (("P_curve.png", 0, "Precision"), ("R_curve.png", 1, "Recall"), ("F1_curve.png", 2, "F1")):
        fig, ax = plt.subplots(figsize=(6.4, 4.6), dpi=200)
        for gname, c in zip(groups, colors):
            ax.plot(ths, res[gname][k], lw=1.1, color=c, label=gname)
        y = res["semua label"][k]
        j = int(np.argmax(y)) if k == 2 else int(np.argmin(np.abs(ths - cfg.ML_THRESHOLD)))
        ax.plot(ths, y, lw=3, color=BLUE, label=f"semua label {y[j]:.2f} pada ambang {ths[j]:.2f}")
        ax.set_xlabel("Ambang sigmoid (confidence)"); ax.set_ylabel(ylab); ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
        ax.set_title(f"{ylab}-Confidence Curve — kepala jamak, split test", fontsize=10.5)
        ax.legend(fontsize=7.5, loc="lower center" if k != 0 else "lower right"); ax.grid(alpha=0.25)
        fig.tight_layout(); fig.savefig(os.path.join(R, name)); plt.close(fig)
    fig, ax = plt.subplots(figsize=(6.4, 4.6), dpi=200)
    for gname, c in zip(groups, colors):
        _, _, _, prec, rec, ap = res[gname]
        ax.plot(rec, prec, lw=1.1, color=c, label=f"{gname} AP {ap:.3f}")
    _, _, _, prec, rec, ap = res["semua label"]
    ax.plot(rec, prec, lw=3, color=BLUE, label=f"semua label AP {ap:.3f}")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    ax.set_title("Precision-Recall Curve — kepala jamak, split test", fontsize=10.5)
    ax.legend(fontsize=7.5, loc="lower left"); ax.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(os.path.join(R, "PR_curve.png")); plt.close(fig)
    return {g: round(res[g][5], 4) for g in res}


def labels_plot():
    tr = json.load(open(cfg.gold_path("train"), encoding="utf-8"))
    qt = Counter(q["question_type"] for q in tr)
    at = Counter(q["answer_type"] for q in tr)
    ans = Counter(a for q in tr for a in q["answers"])
    fig = plt.figure(figsize=(12, 7.5), dpi=200)
    ax1 = fig.add_subplot(2, 2, (1, 2))
    ks = sorted(qt, key=lambda k: -qt[k])
    ax1.bar(ks, [qt[k] for k in ks], color=BLUE)
    ax1.set_title("Jumlah soal latih per tipe pertanyaan (train, 12.585 soal)", fontsize=10.5)
    ax1.tick_params(axis="x", rotation=60, labelsize=8); ax1.set_ylabel("jumlah soal")
    ax2 = fig.add_subplot(2, 2, 3)
    ax2.pie([at["open_ended"], at["multi_label"]], labels=[f"tunggal\n{at['open_ended']}", f"jamak\n{at['multi_label']}"],
            colors=[BLUE, "#9ec5f4"], startangle=90, textprops={"fontsize": 9})
    ax2.set_title("Jenis jawaban", fontsize=10.5)
    ax3 = fig.add_subplot(2, 2, 4)
    top = ans.most_common(20)[::-1]
    ax3.barh([a for a, _ in top], [n for _, n in top], color=BLUE)
    ax3.set_title("20 jawaban terbanyak (train)", fontsize=10.5); ax3.tick_params(labelsize=7.5)
    fig.tight_layout(); fig.savefig(os.path.join(R, "labels.jpg")); plt.close(fig)


def pred_mosaic():
    gold = json.load(open(cfg.gold_path("test"), encoding="utf-8"))
    L = json.load(open(os.path.join(C, "baseline_pred_test_id.json"), encoding="utf-8"))
    imgs = ["808b0360-reject_9.jpg", "50499d44-golek_kuning_2.jpg", "00467bb4-IMG_20210703_152313.jpg",
            "eb23bb85-reject_6.jpg"]
    want = ["count_total", "dominant", "which_colors", "overall", "grades_on_side"]
    fig, axs = plt.subplots(2, 2, figsize=(12, 13.5), dpi=170)
    for ax, im in zip(axs.ravel(), imgs):
        path = os.path.join(cfg.IMAGES_DIR, "test", im)
        img = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
        ax.imshow(img); ax.axis("off")
        lines = []
        for q in gold:
            if q["image"] == im and q["question_type"] in want and len(lines) < 4:
                p = L[str(q["question_id"])]; ok = set(p) == set(q["answers"])
                lines.append(f"{'✓' if ok else '✗'} {q['question']}\n    gold: {', '.join(q['answers'])} | "
                             f"LSTM: {', '.join(p)}")
        ax.set_title(im, fontsize=9)
        ax.text(0.0, -0.02, "\n".join(lines), transform=ax.transAxes, va="top", fontsize=7.8,
                family="DejaVu Sans")
    fig.suptitle("Contoh prediksi baseline YOLO+LSTM pada split test (✓ = benar, ✗ = salah)", fontsize=12, family="DejaVu Sans")
    fig.tight_layout(h_pad=10, rect=(0, 0.04, 1, 0.98)); fig.savefig(os.path.join(R, "val_batch0_pred.jpg")); plt.close(fig)


def per_type_csv():
    d = json.load(open(os.path.join(C, "report_data.json"), encoding="utf-8"))
    with open(os.path.join(R, "per_type_test.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["track", "question_type", "level", "answer_type", "n", "template", "lstm_seed42",
                    "lstm_mean5", "lstm_sd5"])
        for r in d["types"]:
            w.writerow([r["track"], r["qt"], r["level"], r["atype"], r["n"], r["t"], r["b"], r["mean"], r["sd"]])


if __name__ == "__main__":
    log = write_args_results()
    v, oe_pairs, P, T, _ = test_outputs()
    confusion(v, oe_pairs)
    aps = curves(v, P, T)
    labels_plot(); pred_mosaic(); per_type_csv()
    json.dump({"ap_multilabel_test": aps, "oe_acc_test": sum(g == p for g, p in oe_pairs) / len(oe_pairs)},
              open(os.path.join(R, "summary.json"), "w"), indent=2)
    print("OK ->", R, aps)
