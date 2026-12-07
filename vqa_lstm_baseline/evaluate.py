"""
Evaluasi baseline YOLO+LSTM pada TEST + perbandingan dengan metode template.
(Revisi 23 Sep 2026: dataset 22 tipe, Jalur A/B/C, gold string utuh, 5 seed.)

  * Metrik IDENTIK dengan vqa/eval_vqa.Acc:
      open_ended  -> accuracy (exact match)
      multi_label -> Precision/Recall/F1 (micro, dikumpulkan per tipe) + Subset-EM
  * Gold dipakai APA ADANYA (string utuh, mis. "Class 1:3", "Extra Class:Kuning")
    -> baseline & template dinilai dengan gold dan metrik yang sama persis.
    Diagnostik tambahan: breakdown dinilai juga di level label (buang ":N").
  * Kepala dipilih per question_type (cfg.head_of). Kepala ML: label dengan
    sigmoid > ambang; bila kosong, ambil label ber-skor tertinggi (top-1).
    object_color yang gold-nya open_ended dinilai benar hanya bila himpunan
    prediksi tepat berisi 1 warna yang sama.
  * Angka template dibaca dari data/vqa/eval_results_test_id.json.

Hasil (cache/):
  baseline_eval_test_id.json          — metrik seed utama (format = eval_results paper)
  baseline_eval_test_id_seed{S}.json  — metrik tiap seed lain
  baseline_eval_test_id_seeds.json    — ringkasan mean ± sd lintas seed

Jalankan:  python evaluate.py
"""

import json
import os
import statistics
import time
from collections import defaultdict

import torch
from torch.utils.data import DataLoader

import cfg
from build_vocab import load as load_vocab
from dataset import VQADataset, collate
from model import VQALSTM
from train import ckpt_path

TEMPLATE_EVAL = os.path.join(cfg.DATA_VQA, "eval_results_test_id.json")
BREAKDOWN = {"grade_breakdown", "color_breakdown"}


# --- akumulator metrik: identik dengan vqa/eval_vqa.Acc ---
class Acc:
    def __init__(self):
        self.correct = self.total_oe = 0
        self.tp = self.fp = self.fn = self.subset_ok = self.total_ml = 0
        self.answer_type = None

    def add_open(self, s_ans, g_ans):
        self.answer_type = "open_ended"; self.total_oe += 1
        s = s_ans[0].strip() if s_ans else ""
        g = g_ans[0].strip() if g_ans else ""
        if s == g:
            self.correct += 1

    def add_multi(self, s_ans, g_ans):
        self.answer_type = "multi_label"; self.total_ml += 1
        s, g = set(s_ans), set(g_ans)
        self.tp += len(s & g); self.fp += len(s - g); self.fn += len(g - s)
        if s == g:
            self.subset_ok += 1

    def report(self):
        if self.answer_type == "open_ended":
            n = self.total_oe
            return {"answer_type": "open_ended", "n": n,
                    "accuracy": round(self.correct / n, 4) if n else None}
        n = self.total_ml
        p = self.tp / (self.tp + self.fp) if (self.tp + self.fp) else 0.0
        r = self.tp / (self.tp + self.fn) if (self.tp + self.fn) else 0.0
        f1 = 2 * p * r / (p + r) if (p + r) else 0.0
        return {"answer_type": "multi_label", "n": n,
                "precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4),
                "subset_em": round(self.subset_ok / n, 4) if n else None}


def metric_val(rep):
    if rep is None:
        return None
    return rep["accuracy"] if rep["answer_type"] == "open_ended" else rep["f1"]


@torch.no_grad()
def run(seed=cfg.SEED, split="test", lang=cfg.LANG):
    device = "cpu"
    v = load_vocab()
    oe_inv = {i: a for a, i in v["oe2idx"].items()}
    ml_inv = {i: a for a, i in v["ml2idx"].items()}

    ck = torch.load(ckpt_path(seed), map_location=device)
    model = VQALSTM(ck["n_words"], ck["n_oe"], ck["n_ml"]).to(device)
    model.load_state_dict(ck["state"]); model.eval()

    ds = VQADataset(split, lang)
    with open(cfg.gold_path(split, lang), encoding="utf-8") as fh:
        gold = {g["question_id"]: g for g in json.load(fh)}

    per_type = defaultdict(Acc)
    per_tl = defaultdict(Acc)            # (track, level, answer_type)
    per_type_label = defaultdict(Acc)    # diagnostik breakdown level-label
    predictions = {}

    # waktu inferensi kepala LSTM saja (fitur YOLO sudah di-cache), batch=1
    one = DataLoader(ds, batch_size=1, shuffle=False, collate_fn=collate)
    t0 = time.perf_counter()
    outs = []
    for b in one:
        lo, lm = model(b["q_idx"], b["q_len"], b["visual"])
        outs.append((b["qid"][0], lo[0], torch.sigmoid(lm[0])))
    ms_per_q = (time.perf_counter() - t0) * 1000 / len(outs)

    for qid, lo, pm in outs:
        g = gold[qid]
        qt, at = g["question_type"], g["answer_type"]
        track, level = cfg.track_of(qt), cfg.level_of(qt)
        key = (track, level, at)
        if cfg.head_of(qt) == "oe":
            s_ans = [oe_inv.get(int(lo.argmax()), "<UNK>")]
        else:
            s_ans = [ml_inv[j] for j in range(len(ml_inv)) if pm[j] > cfg.ML_THRESHOLD]
            if not s_ans:
                s_ans = [ml_inv[int(pm.argmax())]]
        predictions[qid] = s_ans

        if at == "open_ended":
            g_ans = [str(g["answer"])]
            s_one = s_ans if len(s_ans) == 1 else ["|".join(sorted(s_ans))]
            per_type[qt].add_open(s_one, g_ans); per_tl[key].add_open(s_one, g_ans)
        else:
            g_ans = list(g["answers"])
            per_type[qt].add_multi(s_ans, g_ans); per_tl[key].add_multi(s_ans, g_ans)
            if qt in BREAKDOWN:
                per_type_label[qt].add_multi([a.split(":")[0] for a in s_ans],
                                             [a.split(":")[0] for a in g_ans])

    results = {
        "config": {"split": split, "lang": lang, "model": "YOLO+LSTM baseline",
                   "seed": seed, "yolo": cfg.MODEL_YOLO,
                   "conf": cfg.PRED_CONF, "imgsz": cfg.PRED_IMGSZ,
                   "nms_iou": cfg.PRED_NMS_IOU, "match_iou": cfg.MATCH_IOU,
                   "ml_threshold": cfg.ML_THRESHOLD, "visual_dim": cfg.VISUAL_DIM,
                   "n_eval": len(outs), "lstm_ms_per_question_cpu": round(ms_per_q, 3)},
        "per_question_type": {qt: per_type[qt].report() for qt in sorted(per_type)},
        "per_question_type_label_level": {qt: per_type_label[qt].report()
                                          for qt in sorted(per_type_label)},
        "aggregate": {},
    }
    for (tr, lv, at), acc in sorted(per_tl.items()):
        results["aggregate"].setdefault(f"Jalur_{tr}", {}).setdefault(lv, {})[at] = acc.report()

    suffix = "" if seed == cfg.SEED else f"_seed{seed}"
    out = os.path.join(cfg.CACHE_DIR, f"baseline_eval_{split}_{lang}{suffix}.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)
    if seed == cfg.SEED:
        with open(os.path.join(cfg.CACHE_DIR, f"baseline_pred_{split}_{lang}.json"),
                  "w", encoding="utf-8") as fh:
            json.dump(predictions, fh, ensure_ascii=False)
    return results


def summarize_seeds(all_res):
    """mean ± sd lintas seed per tipe dan per jalur/level."""
    def ms(vals):
        return {"mean": round(statistics.mean(vals), 4),
                "sd": round(statistics.stdev(vals), 4) if len(vals) > 1 else 0.0,
                "values": vals}
    out = {"seeds": [r["config"]["seed"] for r in all_res],
           "per_question_type": {}, "aggregate": {}}
    for qt in all_res[0]["per_question_type"]:
        out["per_question_type"][qt] = ms([metric_val(r["per_question_type"][qt])
                                           for r in all_res])
    for tr, lvs in all_res[0]["aggregate"].items():
        for lv, ats in lvs.items():
            for at, rep in ats.items():
                k = "f1" if at == "multi_label" else "accuracy"
                out["aggregate"][f"{tr}/{lv}/{at}"] = ms(
                    [r["aggregate"][tr][lv][at][k] for r in all_res])
    path = os.path.join(cfg.CACHE_DIR, f"baseline_eval_test_{cfg.LANG}_seeds.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)
    return out


if __name__ == "__main__":
    all_res = []
    for s in cfg.SEEDS:
        if os.path.exists(ckpt_path(s)):
            r = run(s)
            all_res.append(r)
            a = r["aggregate"]["Jalur_A"]
            print(f"seed {s:2d} | A-global-open acc {a['global']['open_ended']['accuracy']} "
                  f"| A-local-open acc {a['local']['open_ended']['accuracy']} "
                  f"| A-global-multi F1 {a['global']['multi_label']['f1']}")
    summ = summarize_seeds(all_res)
    for k, v in summ["aggregate"].items():
        print(f"  {k:32s} {v['mean']:.4f} ± {v['sd']:.4f}")
    print("Tersimpan di", cfg.CACHE_DIR)
