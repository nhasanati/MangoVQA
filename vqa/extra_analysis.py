"""
Analisis tambahan MangoVQA (menjawab PR reviewer), memakai pipeline yang SAMA dengan
eval_vqa.py (train16, imgsz=480, conf=0.30, NMS iou=0.55 agnostic, IoU cocok 0.5).

  1. error      : error propagation — kontrafaktual bertahap (S0 prediksi -> S1 kelas
                  diperbaiki -> S2 FP/FN diperbaiki -> S3 kotak GT/oracle); tiap QA
                  salah diatribusikan ke tahap pertama yang membuatnya benar
                  (salah grade YOLO / jumlah kotak FP-FN / geometri kotak -> HSV atau
                  posisi-ukuran / penalaran templat), + matriks konfusi & kaskade.
  2. ci         : 95% CI & SD per tipe pertanyaan dan per agregat Jalur, via
                  cluster bootstrap tingkat citra (QA dalam satu citra berkorelasi).
  3. latency    : latensi per tahap (load, deteksi, templat, parsing+lookup) dan
                  memori (GPU peak, RSS proses) di GPU dan CPU.
  4. balance    : keseimbangan multi-answer antar split train/val/test.

Contoh:
    python vqa/extra_analysis.py --tasks error ci balance
    python vqa/extra_analysis.py --tasks latency --devices cuda cpu
"""

import argparse
import copy
import json
import os
import time
from collections import Counter, defaultdict

import cv2
import numpy as np

import config as C
import eval_vqa as E
import generate_vqa as G

# Root proyek Mango-YOLO (folder induk vqa/), agar skrip bisa dijalankan dari folder mana pun.
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

GRADE_TYPES_LOCAL = {"object_grade", "object_marketable", "object_color_grade"}


# ---------------------------------------------------------------------------
# Util
# ---------------------------------------------------------------------------
def load_gold(out_dir, split, lang):
    with open(os.path.join(out_dir, f"vqa_{split}_{lang}.json"), encoding="utf-8") as fh:
        gold = json.load(fh)
    by_image = defaultdict(list)
    for s in gold:
        by_image[s["image"]].append(s)
    return gold, by_image


def score(qa, sys_ans):
    """Kembalikan dict statistik satu QA (sama persis dengan eval_vqa.Acc)."""
    g = qa["answers"]
    if qa["answer_type"] == "open_ended":
        s0 = sys_ans[0].strip() if sys_ans else ""
        g0 = g[0].strip() if g else ""
        ok = s0 == g0
        return {"ok": ok, "tp": 0, "fp": 0, "fn": 0}
    s, gs = set(sys_ans), set(g)
    return {"ok": s == gs, "tp": len(s & gs), "fp": len(s - gs), "fn": len(gs - s)}


def match_boxes(gt, pred, thr):
    """Greedy class-agnostic matching berdasarkan IoU menurun. -> list (gi, pi, iou)."""
    pairs = sorted(((E.iou(g["bbox"], p["bbox"]), gi, pi)
                    for gi, g in enumerate(gt) for pi, p in enumerate(pred)), reverse=True)
    used_g, used_p, out = set(), set(), []
    for j, gi, pi in pairs:
        if j < thr:
            break
        if gi in used_g or pi in used_p:
            continue
        used_g.add(gi); used_p.add(pi); out.append((gi, pi, j))
    return out


def image_det_errors(gt, pred, thr):
    m = match_boxes(gt, pred, thr)
    tp_ok = sum(1 for gi, pi, _ in m if gt[gi]["cls"] == pred[pi]["cls"])
    tp_mis = len(m) - tp_ok
    fn = len(gt) - len(m)
    fp = len(pred) - len(m)
    kinds = []
    if tp_mis: kinds.append("misclass")
    if fn: kinds.append("FN")
    if fp: kinds.append("FP")
    return {"n_gt": len(gt), "n_pred": len(pred), "tp_correct": tp_ok,
            "tp_misclass": tp_mis, "fn": fn, "fp": fp,
            "category": "+".join(kinds) if kinds else "clean"}


# ---------------------------------------------------------------------------
# 1. Jalankan evaluasi per-QA (sistem & oracle), simpan catatan
# ---------------------------------------------------------------------------
def answer_sets(meta, boxes, img, lang):
    """Jalankan templat pada satu himpunan kotak -> (lookup global, kotak terenrich)."""
    bx = copy.deepcopy(boxes)
    return E.system_global_lookup(meta, bx, img, lang), bx


def local_ans(qa, boxes, lang, thr):
    gbb = tuple(qa["bbox"])
    best, bj = None, 0.0
    for b in boxes:
        j = E.iou(gbb, b["bbox"])
        if j > bj:
            best, bj = b, j
    if best is not None and bj >= thr:
        return E.system_local_answer(qa["question_type"], best, lang)
    return []


COLOUR_QTYPES = E.COLOR_TYPES | E.COMPOSITE_TYPES
CAUSE_BY_STAGE = {1: "yolo_grade_misclassification", 2: "box_count_error_FP_FN"}


def run_records(data_root, split, lang, conf, iou_thr, out_dir):
    """Kontrafaktual bertahap per citra:
       S0 = kotak prediksi (sistem)
       S1 = S0 dengan kelas kotak tercocok diganti kelas GT       (perbaiki klasifikasi)
       S2 = S1 tanpa FP + kotak GT untuk FN                        (perbaiki jumlah kotak)
       S3 = kotak GT (oracle)                                      (perbaiki geometri kotak)
    Kesalahan QA di S0 diatribusikan ke tahap pertama yang membuatnya benar.
    """
    from ultralytics import YOLO
    gold, by_image = load_gold(out_dir, split, lang)
    images_dir = os.path.join(data_root, "images", split)
    labels_dir = os.path.join(data_root, "labels", split)
    model = YOLO(E.MODEL_PATH)

    records, images = [], {}
    for img_name, qas in by_image.items():
        stem = os.path.splitext(img_name)[0]
        img_path = G.find_image(images_dir, stem)
        img = cv2.imread(img_path)
        meta = {"image": img_name, "image_path": img_path, "split": split, "lang": lang}
        gt = G.parse_label_file(os.path.join(labels_dir, stem + ".txt"))
        pred = E.predict_boxes(model, img_path, conf)
        det = image_det_errors(gt, pred, iou_thr)
        m = match_boxes(gt, pred, iou_thr)
        det["confusions"] = [(C.GRADE_LABEL["en"][gt[gi]["cls"]],
                              C.GRADE_LABEL["en"][pred[pi]["cls"]]) for gi, pi, _ in m]
        det["missed_gt"] = [C.GRADE_LABEL["en"][gt[gi]["cls"]] for gi in range(len(gt))
                            if gi not in {x[0] for x in m}]
        det["fp_pred"] = [C.GRADE_LABEL["en"][pred[pi]["cls"]] for pi in range(len(pred))
                          if pi not in {x[1] for x in m}]
        images[img_name] = det

        s1 = copy.deepcopy(pred)
        for gi, pi, _ in m:
            s1[pi]["cls"] = gt[gi]["cls"]
        s2 = [s1[pi] for _, pi, _ in m] + [gt[gi] for gi in range(len(gt))
                                           if gi not in {x[0] for x in m}]
        stages = [answer_sets(meta, S, img, lang) for S in (pred, s1, s2, gt)]

        for qa in qas:
            qt, lvl = qa["question_type"], qa["level"]
            oks = []
            for glut, bx in stages:
                ans = (glut.get((qt, qa["question"]), (None, []))[1] if lvl == "global"
                       else local_ans(qa, bx, lang, iou_thr))
                oks.append(score(qa, ans))
            st = oks[0]
            rec = {"image": img_name, "qtype": qt, "track": E.track_of(qt), "level": lvl,
                   "atype": qa["answer_type"], "img_cat": det["category"],
                   "ok": st["ok"], "tp": st["tp"], "fp": st["fp"], "fn": st["fn"],
                   "stage_ok": [o["ok"] for o in oks], "oracle_ok": oks[3]["ok"]}
            if not st["ok"]:
                k = next((i for i in (1, 2, 3) if oks[i]["ok"]), None)
                if k in CAUSE_BY_STAGE:
                    rec["cause"] = CAUSE_BY_STAGE[k]
                elif k == 3:
                    rec["cause"] = ("hsv_colour_on_shifted_box" if qt in COLOUR_QTYPES
                                    else "box_geometry_position_size")
                else:
                    rec["cause"] = "template_reasoning"
            records.append(rec)
    return records, images


# ---------------------------------------------------------------------------
# Metrik dari catatan
# ---------------------------------------------------------------------------
def metric(recs):
    if not recs:
        return None
    if recs[0]["atype"] == "open_ended":
        return {"n": len(recs), "accuracy": sum(r["ok"] for r in recs) / len(recs)}
    tp = sum(r["tp"] for r in recs); fp = sum(r["fp"] for r in recs)
    fn = sum(r["fn"] for r in recs)
    p = tp / (tp + fp) if tp + fp else 0.0
    r_ = tp / (tp + fn) if tp + fn else 0.0
    return {"n": len(recs), "f1": 2 * p * r_ / (p + r_) if p + r_ else 0.0,
            "subset_em": sum(r["ok"] for r in recs) / len(recs)}


def group_keys(r):
    return [("type", r["qtype"]), ("agg", f"{r['track']}|{r['level']}|{r['atype']}")]


def error_analysis(records, images):
    out = {}
    # (a) oracle: templat di atas kotak GT
    orc = defaultdict(lambda: [0, 0])
    for r in records:
        orc[r["track"]][0] += r["oracle_ok"]; orc[r["track"]][1] += 1
    out["oracle_template_on_gt_boxes"] = {
        t: {"n": n, "correct": c, "accuracy": c / n} for t, (c, n) in sorted(orc.items())}
    out["oracle_failures"] = [r for r in records if not r["oracle_ok"]]

    # (b) kesalahan deteksi tingkat citra
    tot = Counter()
    for d in images.values():
        for k in ("n_gt", "n_pred", "tp_correct", "tp_misclass", "fn", "fp"):
            tot[k] += d[k]
    cats = Counter(d["category"] for d in images.values())
    out["detection_errors"] = {"totals": dict(tot), "image_categories": dict(cats),
                               "n_images": len(images)}

    # (c) sebab kesalahan QA per jalur
    wrong = [r for r in records if not r["ok"]]
    by = defaultdict(Counter)
    for r in wrong:
        by[r["track"]][r["cause"]] += 1
        by["ALL"][r["cause"]] += 1
    n_by = Counter(r["track"] for r in records)
    n_by["ALL"] = len(records)
    out["qa_error_causes"] = {
        t: {"n_qa": n_by[t], "n_wrong": sum(c.values()),
            "causes": dict(c.most_common())} for t, c in sorted(by.items())}

    # (c2) sebab per tipe pertanyaan
    pt = defaultdict(Counter)
    nt = Counter(r["qtype"] for r in records)
    for r in wrong:
        pt[r["qtype"]][r["cause"]] += 1
    out["qa_error_causes_by_qtype"] = {
        q: {"track": E.track_of(q), "n_qa": nt[q], "n_wrong": sum(pt[q].values()),
            "causes": dict(pt[q])} for q in sorted(nt)}
    # (c3) matriks konfusi deteksi (kotak tercocok) + FN/FP
    conf_m = Counter(); miss = Counter(); fpc = Counter()
    for d in images.values():
        conf_m.update(f"{g} -> {p}" for g, p in d["confusions"])
        miss.update(d["missed_gt"]); fpc.update(d["fp_pred"])
    out["detection_confusion"] = {"matched_gt_to_pred": dict(sorted(conf_m.items())),
                                  "missed_gt_by_class": dict(miss),
                                  "false_positive_by_pred_class": dict(fpc)}
    # (c4) kaskade per pasangan salah-grade: QA salah di citra yg memuat pasangan itu
    casc = defaultdict(lambda: {"images": 0, "wrong_qa": 0, "wrong_by_qtype": Counter()})
    for name, d in images.items():
        pairs = {f"{g} -> {p}" for g, p in d["confusions"] if g != p}
        for pr in pairs:
            casc[pr]["images"] += 1
            for r in wrong:
                if r["image"] == name and r["cause"] == "yolo_grade_misclassification":
                    casc[pr]["wrong_qa"] += 1
                    casc[pr]["wrong_by_qtype"][r["qtype"]] += 1
    out["misclassification_cascade"] = {k: {**v, "wrong_by_qtype": dict(v["wrong_by_qtype"])}
                                        for k, v in sorted(casc.items())}
    # (c5) jawaban benar 'kebetulan' (benar di S0 tapi salah setelah kelas diperbaiki)
    out["lucky_correct_at_S0"] = sum(1 for r in records if r["ok"] and not r["stage_ok"][1])

    # (d) propagasi: akurasi (subset-EM utk multi) per kategori citra
    prop = {}
    for cat in sorted(cats):
        rs = [r for r in records if r["img_cat"] == cat]
        prop[cat] = {"n_images": cats[cat], "n_qa": len(rs),
                     "qa_correct_rate": sum(r["ok"] for r in rs) / len(rs),
                     "trackA_correct_rate": (lambda a: sum(x["ok"] for x in a) / len(a) if a else None)(
                         [r for r in rs if r["track"] == "A"])}
    out["propagation_by_image_category"] = prop

    # (e) amplifikasi: QA salah per 1 kesalahan deteksi
    n_det_err = tot["tp_misclass"] + tot["fn"] + tot["fp"]
    wrong_err_imgs = sum(1 for r in wrong if r["img_cat"] != "clean")
    out["amplification"] = {"detection_errors": n_det_err,
                            "wrong_qa_in_error_images": wrong_err_imgs,
                            "wrong_qa_per_detection_error":
                                wrong_err_imgs / n_det_err if n_det_err else None}
    out["error_images"] = {k: v for k, v in images.items() if v["category"] != "clean"}
    return out


# ---------------------------------------------------------------------------
# 2. Cluster bootstrap CI
# ---------------------------------------------------------------------------
def bootstrap_ci(records, B=2000, seed=42):
    imgs = sorted({r["image"] for r in records})
    idx = {im: i for i, im in enumerate(imgs)}
    keys = sorted({k for r in records for k in group_keys(r)})
    kidx = {k: i for i, k in enumerate(keys)}
    atype_of = {}
    # stat: 0 ok, 1 n, 2 tp, 3 fp, 4 fn
    M = np.zeros((len(imgs), len(keys), 5))
    for r in records:
        for k in group_keys(r):
            atype_of[k] = r["atype"]
            v = M[idx[r["image"]], kidx[k]]
            v += (r["ok"], 1, r["tp"], r["fp"], r["fn"])

    def stat(S, k):
        ok, n, tp, fp, fn = S[..., kidx[k], 0], S[..., kidx[k], 1], S[..., kidx[k], 2], \
            S[..., kidx[k], 3], S[..., kidx[k], 4]
        with np.errstate(invalid="ignore", divide="ignore"):
            if atype_of[k] == "open_ended":
                return ok / n
            return np.where(2 * tp + fp + fn > 0, 2 * tp / (2 * tp + fp + fn), 0.0)

    rng = np.random.default_rng(seed)
    W = rng.multinomial(len(imgs), np.full(len(imgs), 1 / len(imgs)), size=B)  # B x I
    S_boot = np.einsum("bi,ikc->bkc", W, M)
    S_full = M.sum(0)
    res = {}
    for k in keys:
        pt = float(stat(S_full, k))
        bs = stat(S_boot, k)
        bs = bs[~np.isnan(bs)]
        res[f"{k[0]}:{k[1]}"] = {
            "metric": "accuracy" if atype_of[k] == "open_ended" else "micro_f1",
            "n_qa": int(S_full[kidx[k], 1]),
            "n_images": int((M[:, kidx[k], 1] > 0).sum()),
            "point": round(pt, 4), "sd": round(float(bs.std(ddof=1)), 4),
            "ci95_low": round(float(np.percentile(bs, 2.5)), 4),
            "ci95_high": round(float(np.percentile(bs, 97.5)), 4)}
    return {"method": f"cluster bootstrap over images, B={B}, seed={seed}, percentile CI",
            "n_images": len(imgs), "results": res}


# ---------------------------------------------------------------------------
# 3. Latensi & memori
# ---------------------------------------------------------------------------
def latency(data_root, split, lang, conf, out_dir, device, repeats=3, warmup=10):
    import psutil
    import torch
    from ultralytics import YOLO
    import vqa_engine as VE

    proc = psutil.Process()
    rss0 = proc.memory_info().rss
    _, by_image = load_gold(out_dir, split, lang)
    images_dir = os.path.join(data_root, "images", split)
    items = [(G.find_image(images_dir, os.path.splitext(n)[0]), [q["question"] for q in qs])
             for n, qs in by_image.items()]

    if device == "cuda":
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    model = YOLO(E.MODEL_PATH)
    rss_model = proc.memory_info().rss
    n_params = sum(p.numel() for p in model.model.parameters())
    engine = VE.MangoVQAEngine.__new__(VE.MangoVQAEngine)

    def detect(img):
        r = model.predict(img, conf=conf, iou=E.PRED_NMS_IOU, imgsz=E.PRED_IMGSZ,
                          agnostic_nms=E.PRED_AGNOSTIC, max_det=E.PRED_MAX_DET,
                          device=device, verbose=False)[0]
        xywhn = r.boxes.xywhn.cpu().numpy(); cls = r.boxes.cls.cpu().numpy().astype(int)
        return [{"cls": int(c), "bbox": tuple(round(float(v), 5) for v in b)}
                for c, b in zip(cls, xywhn)], r.speed

    w_img = cv2.imread(items[0][0])
    for _ in range(warmup):
        detect(w_img)

    T = defaultdict(list); rss_peak = proc.memory_info().rss; n_q = 0
    for _ in range(repeats):
        for path, questions in items:
            t0 = time.perf_counter(); img = cv2.imread(path)
            t1 = time.perf_counter(); boxes, spd = detect(img)
            t2 = time.perf_counter()
            w = G.QAWriter()
            meta = {"image": "input", "image_path": "input", "split": "input", "lang": lang}
            if boxes:
                G.generate_for_image(meta, boxes, img, lang, w)
            t3 = time.perf_counter()
            an = VE.Analysis(boxes=boxes, answer_bank=w.samples, plot_bgr=None, lang=lang)
            tq = []
            for q in questions:
                a = time.perf_counter(); engine.ask_open(an, q); tq.append(time.perf_counter() - a)
            n_q += len(questions)
            T["load_ms"].append((t1 - t0) * 1e3)
            T["detect_ms"].append((t2 - t1) * 1e3)
            T["yolo_pre_ms"].append(spd["preprocess"]); T["yolo_inf_ms"].append(spd["inference"])
            T["yolo_post_ms"].append(spd["postprocess"])
            T["template_ms"].append((t3 - t2) * 1e3)
            T["image_to_answerbank_ms"].append((t3 - t0) * 1e3)
            T["per_question_ms"].extend(x * 1e3 for x in tq)
            T["answer_all_questions_ms"].append(sum(tq) * 1e3)
            rss_peak = max(rss_peak, proc.memory_info().rss)

    def summ(v):
        a = np.array(v)
        return {"mean": round(a.mean(), 3), "sd": round(a.std(ddof=1), 3),
                "median": round(float(np.median(a)), 3),
                "p95": round(float(np.percentile(a, 95)), 3), "n": int(a.size)}

    out = {"device": device,
           "device_name": (torch.cuda.get_device_name(0) if device == "cuda"
                           else __import__("platform").processor()),
           "n_images": len(items), "repeats": repeats, "warmup": warmup,
           "questions_per_image_mean": round(n_q / (len(items) * repeats), 2),
           "model_params": int(n_params),
           "model_file_mb": round(os.path.getsize(E.MODEL_PATH) / 2**20, 2),
           "timing": {k: summ(v) for k, v in T.items()},
           "fps_image_to_answerbank": round(1000 / np.mean(T["image_to_answerbank_ms"]), 1),
           "memory": {"rss_before_model_mb": round(rss0 / 2**20, 1),
                      "rss_after_model_load_mb": round(rss_model / 2**20, 1),
                      "rss_peak_mb": round(rss_peak / 2**20, 1)}}
    if device == "cuda":
        out["memory"]["gpu_peak_allocated_mb"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
        out["memory"]["gpu_peak_reserved_mb"] = round(torch.cuda.max_memory_reserved() / 2**20, 1)
    return out


# ---------------------------------------------------------------------------
# 4. Keseimbangan multi-answer antar split
# ---------------------------------------------------------------------------
def balance(data_root, out_dir, lang):
    from scipy.stats import chi2_contingency
    res, single_multi, sizes_tab = {}, [], []
    for split in ("train", "val", "test"):
        gold, by_image = load_gold(out_dir, split, lang)
        ml = [s for s in gold if s["answer_type"] == "multi_label"]
        none = G.NONE_TOKEN[lang]
        sz = Counter(min(len(s["answers"]), 3) for s in ml
                     if s["answers"] != [none])
        n_none = sum(1 for s in ml if s["answers"] == [none])
        labels_dir = os.path.join(data_root, "labels", split)
        n_obj = Counter(); n_grades = Counter()
        for img in by_image:
            b = G.parse_label_file(os.path.join(labels_dir, os.path.splitext(img)[0] + ".txt"))
            n_obj[min(len(b), 3)] += 1
            n_grades[min(len({x["cls"] for x in b}), 2)] += 1
        res[split] = {
            "n_images": len(by_image), "n_qa": len(gold), "n_multi_label": len(ml),
            "multi_label_share": round(len(ml) / len(gold), 4),
            "multi_label_answer_size": {"none_token": n_none, "1": sz[1], "2": sz[2],
                                        "3+": sz[3]},
            "multi_label_with_>=2_answers": sz[2] + sz[3],
            "share_of_ml_with_>=2_answers": round((sz[2] + sz[3]) / len(ml), 4),
            "share_of_all_qa_with_>=2_answers": round((sz[2] + sz[3]) / len(gold), 4),
            "images_by_mango_count": {"1": n_obj[1], "2": n_obj[2], "3+": n_obj[3]},
            "images_with_>=2_grades": n_grades[2],
            "multi_label_by_type": dict(sorted(Counter(s["question_type"] for s in ml).items())),
        }
        single_multi.append([len(gold) - len(ml), len(ml)])
        sizes_tab.append([n_none + sz[1], sz[2] + sz[3]])

    def chi(tab):
        chi2, p, dof, _ = chi2_contingency(tab)
        n = np.sum(tab); k = min(len(tab), len(tab[0])) - 1
        return {"table": tab, "chi2": round(chi2, 3), "dof": dof, "p": round(p, 4),
                "cramers_v": round(float(np.sqrt(chi2 / (n * k))), 4)}
    res["tests"] = {
        "single_vs_multi_label_by_split": chi(single_multi),
        "ml_answer_size_1_vs_>=2_by_split": chi(sizes_tab),
    }
    return res


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=["error", "ci", "balance", "latency"])
    ap.add_argument("--devices", nargs="+", default=["cuda", "cpu"])
    ap.add_argument("--data-root", default=os.path.join(PROJECT_ROOT, "data", "4-class"))
    ap.add_argument("--out", default=os.path.join(PROJECT_ROOT, "data", "vqa"))
    ap.add_argument("--lang", default="id")
    ap.add_argument("--split", default="test")
    ap.add_argument("--conf", type=float, default=0.30)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--B", type=int, default=2000)
    a = ap.parse_args()
    res_dir = os.path.join(a.out, "extra_analysis")
    os.makedirs(res_dir, exist_ok=True)

    def dump(name, obj):
        p = os.path.join(res_dir, f"{name}_{a.split}_{a.lang}.json")
        with open(p, "w", encoding="utf-8") as fh:
            json.dump(obj, fh, ensure_ascii=False, indent=2, default=float)
        print("->", p)

    if {"error", "ci"} & set(a.tasks):
        records, images = run_records(a.data_root, a.split, a.lang, a.conf, a.iou, a.out)
        # sanity: harus sama dengan eval_results resmi
        chk = {}
        for r in records:
            chk.setdefault(f"{r['track']}|{r['level']}|{r['atype']}", []).append(r)
        dump("sanity_aggregate", {k: metric(v) for k, v in sorted(chk.items())})
        if "error" in a.tasks:
            dump("error_propagation", error_analysis(records, images))
        if "ci" in a.tasks:
            dump("bootstrap_ci", bootstrap_ci(records, B=a.B))
    if "balance" in a.tasks:
        dump("multianswer_balance", balance(a.data_root, a.out, a.lang))
    if "latency" in a.tasks:
        for d in a.devices:
            dump(f"latency_{d}", latency(a.data_root, a.split, a.lang, a.conf, a.out, d))


if __name__ == "__main__":
    main()
