"""
Uji signifikansi berpasangan Template vs YOLO+LSTM pada TEST.

1. Bangkitkan ulang jawaban template PER SOAL memakai fungsi vqa/eval_vqa.py
   (tidak diubah; hanya di-import) -> cache/template_pred_test_id.json.
   Sanity check: metrik hasil rekonstruksi harus sama persis dengan
   data/vqa/eval_results_test_id.json.
2. McNemar exact (binomial) atas benar/salah per soal
   (open_ended: exact match; multi_label: subset exact match) — per jalur & total.
3. Bootstrap berpasangan per CITRA (10.000 resampel) utk selisih rata-rata makro
   per tipe (Template − LSTM) -> interval kepercayaan 95%.

Jalankan:  python significance.py
"""

import json
import os
import random
import sys
from collections import defaultdict

import cv2
from scipy.stats import binomtest

import cfg

sys.path.insert(0, cfg.VQA_DIR)
import eval_vqa as EV   # noqa: E402

C = cfg.CACHE_DIR


def template_predictions(split="test", lang=cfg.LANG):
    from ultralytics import YOLO
    with open(cfg.gold_path(split, lang), encoding="utf-8") as fh:
        gold = json.load(fh)
    by_image = defaultdict(list)
    for s in gold:
        by_image[s["image"]].append(s)
    images_dir = os.path.join(cfg.IMAGES_DIR, split)
    model = YOLO(EV.MODEL_PATH)
    per_type = EV.new_acc_dict()
    per_tl = EV.new_acc_dict()
    preds = {}
    for img_name, qas in by_image.items():
        stem = os.path.splitext(img_name)[0]
        img_path = EV.G.find_image(images_dir, stem)
        img = cv2.imread(img_path)
        meta = {"image": img_name, "image_path": img_path, "split": split, "lang": lang}
        pred_boxes = EV.predict_boxes(model, img_path, cfg.PRED_CONF)
        glut = EV.system_global_lookup(meta, pred_boxes, img, lang)
        for qa in qas:
            qt, at = qa["question_type"], qa["answer_type"]
            if qa["level"] == "global":
                _sat, sys_ans = glut.get((qt, qa["question"]), (at, []))
            else:
                gbb = tuple(qa["bbox"]); best, best_iou = None, 0.0
                for pb in pred_boxes:
                    j = EV.iou(gbb, pb["bbox"])
                    if j > best_iou:
                        best, best_iou = pb, j
                sys_ans = (EV.system_local_answer(qt, best, lang)
                           if best is not None and best_iou >= cfg.MATCH_IOU else [])
            preds[qa["question_id"]] = sys_ans
            key = (EV.track_of(qt), qa["level"], at)
            if at == "open_ended":
                per_type[qt].add_open(sys_ans, qa["answers"]); per_tl[key].add_open(sys_ans, qa["answers"])
            else:
                per_type[qt].add_multi(sys_ans, qa["answers"]); per_tl[key].add_multi(sys_ans, qa["answers"])
    return gold, preds, {qt: a.report() for qt, a in per_type.items()}


def correct(qa, ans):
    """Benar/salah per soal: exact match (open) / subset exact match (multi)."""
    if qa["answer_type"] == "open_ended":
        s = ans[0].strip() if ans else ""
        return s == str(qa["answers"][0]).strip()
    return set(ans) == set(qa["answers"])


def mcnemar(pairs):
    b = sum(1 for t, l in pairs if t and not l)    # template benar, LSTM salah
    c = sum(1 for t, l in pairs if l and not t)    # LSTM benar, template salah
    p = binomtest(b, b + c, 0.5).pvalue if b + c else 1.0
    return {"n": len(pairs), "template_only": b, "lstm_only": c, "p_value": round(p, 4)}


def type_score(qas, preds):
    """Skor per tipe, sama dengan metrik paper (acc / micro-F1)."""
    acc = EV.Acc()
    for qa in qas:
        a = preds[qa["question_id"]]
        if qa["answer_type"] == "open_ended":
            acc.add_open(a, qa["answers"])
        else:
            acc.add_multi(a, qa["answers"])
    r = acc.report()
    return r["accuracy"] if r["answer_type"] == "open_ended" else r["f1"]


def main():
    gold, tpred, trep = template_predictions()
    ref = json.load(open(os.path.join(cfg.DATA_VQA, "eval_results_test_id.json")))["per_question_type"]
    mism = [qt for qt in ref if ref[qt] != trep[qt]]
    print("Sanity rekonstruksi template:", "IDENTIK" if not mism else f"BEDA di {mism}")
    with open(os.path.join(C, "template_pred_test_id.json"), "w", encoding="utf-8") as fh:
        json.dump(tpred, fh, ensure_ascii=False)

    lpred = {int(k): v for k, v in
             json.load(open(os.path.join(C, "baseline_pred_test_id.json"), encoding="utf-8")).items()}

    # --- McNemar ---
    groups = defaultdict(list)
    for qa in gold:
        pair = (correct(qa, tpred[qa["question_id"]]), correct(qa, lpred[qa["question_id"]]))
        groups["Semua (22 tipe)"].append(pair)
        groups[f"Jalur {cfg.track_of(qa['question_type'])}"].append(pair)
        groups[qa["question_type"]].append(pair)
    mc = {k: mcnemar(v) for k, v in groups.items()}

    # --- bootstrap per citra utk selisih makro ---
    by_img = defaultdict(list)
    for qa in gold:
        by_img[qa["image"]].append(qa)
    imgs = sorted(by_img)
    rng = random.Random(cfg.SEED)

    def macro_diff(sample_imgs, track=None):
        per_t = defaultdict(list)
        for im in sample_imgs:
            for qa in by_img[im]:
                if track is None or cfg.track_of(qa["question_type"]) == track:
                    per_t[qa["question_type"]].append(qa)
        ts = [type_score(q, tpred) for q in per_t.values()]
        ls = [type_score(q, lpred) for q in per_t.values()]
        return sum(ts) / len(ts) - sum(ls) / len(ls)

    boot = {}
    for track in (None, "A"):
        obs = macro_diff(imgs, track)
        ds = sorted(macro_diff([rng.choice(imgs) for _ in imgs], track) for _ in range(10000))
        boot["Semua (22 tipe)" if track is None else "Jalur A"] = {
            "diff": round(obs, 4), "ci95": [round(ds[250], 4), round(ds[9749], 4)],
            "p_le0": round(sum(1 for d in ds if d <= 0) / len(ds), 4)}
    out = {"template_reconstruction_identical": not mism, "mcnemar": mc, "bootstrap": boot}
    with open(os.path.join(C, "significance_test_id.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)
    for k in ["Semua (22 tipe)", "Jalur A", "Jalur B", "Jalur C"]:
        print(k, mc[k])
    print(boot)


if __name__ == "__main__":
    main()
