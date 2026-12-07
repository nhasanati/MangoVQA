"""
Evaluasi baseline CNN+LSTM di split TEST — metrik & aturan penilaian IDENTIK dengan Baseline 1
(kelas Acc dari vqa_lstm_baseline/evaluate.py, sama dengan vqa/eval_vqa.py), lalu uji berpasangan
terhadap MangoVQA (template) dan YOLO+LSTM (seed 42): McNemar per soal.

Jalankan:  python cnn_evaluate.py --variant resnet50_frozen
Hasil (cache/<varian>/):  eval_test_seed{S}.json, eval_test_seeds.json, pred_test.json, compare_test.json
"""
import argparse
import json
import os
import statistics
from collections import defaultdict

import torch
from scipy.stats import binomtest
from torch.utils.data import DataLoader

import cnn_cfg as C
from cnn_cfg import B
from build_vocab import load as load_vocab
from evaluate import Acc, metric_val                       # dari Baseline 1 (dibaca saja)
from cnn_data_model import CNNLSTM, CNNVQADataset, collate
from cnn_train import ckpt_path

BREAKDOWN = {"grade_breakdown", "color_breakdown"}


@torch.no_grad()
def run(variant, seed):
    v = load_vocab()
    oe_inv = {i: a for a, i in v["oe2idx"].items()}
    ml_inv = {i: a for a, i in v["ml2idx"].items()}
    ck = torch.load(ckpt_path(variant, seed), map_location="cpu")
    m = CNNLSTM(ck["n_words"], ck["n_oe"], ck["n_ml"], ck["visual_dim"]); m.load_state_dict(ck["state"]); m.eval()
    ds = CNNVQADataset("test", variant)
    gold = {g["question_id"]: g for g in json.load(open(B.gold_path("test"), encoding="utf-8"))}
    per_type, per_tl, preds = defaultdict(Acc), defaultdict(Acc), {}
    for b in DataLoader(ds, batch_size=256, collate_fn=collate):
        lo, lm = m(b["q_idx"], b["q_len"], b["visual"])
        pm = torch.sigmoid(lm)
        for i, qid in enumerate(b["qid"]):
            g = gold[qid]; qt, at = g["question_type"], g["answer_type"]
            key = (B.track_of(qt), B.level_of(qt), at)
            if B.head_of(qt) == "oe":
                s_ans = [oe_inv.get(int(lo[i].argmax()), "<UNK>")]
            else:
                s_ans = [ml_inv[j] for j in range(len(ml_inv)) if pm[i, j] > C.ML_THRESHOLD] \
                    or [ml_inv[int(pm[i].argmax())]]
            preds[qid] = s_ans
            if at == "open_ended":
                s1 = s_ans if len(s_ans) == 1 else ["|".join(sorted(s_ans))]
                per_type[qt].add_open(s1, [str(g["answer"])]); per_tl[key].add_open(s1, [str(g["answer"])])
            else:
                per_type[qt].add_multi(s_ans, g["answers"]); per_tl[key].add_multi(s_ans, g["answers"])
    res = {"config": {"variant": variant, "seed": seed, "split": "test"},
           "per_question_type": {qt: per_type[qt].report() for qt in sorted(per_type)}, "aggregate": {}}
    for (tr, lv, at), acc in sorted(per_tl.items()):
        res["aggregate"].setdefault(f"Jalur_{tr}", {}).setdefault(lv, {})[at] = acc.report()
    out = C.cache_dir(variant)
    json.dump(res, open(os.path.join(out, f"eval_test_seed{seed}.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    if seed == C.SEED:
        json.dump({str(k): v for k, v in preds.items()}, open(os.path.join(out, "pred_test.json"), "w",
                                                              encoding="utf-8"), ensure_ascii=False)
    return res, preds


def summarize(variant, results):
    def ms(xs):
        return {"mean": round(statistics.mean(xs), 4), "sd": round(statistics.stdev(xs), 4) if len(xs) > 1 else 0.0,
                "values": xs}
    out = {"variant": variant, "seeds": [r["config"]["seed"] for r in results], "per_question_type": {},
           "aggregate": {}, "macro": {}}
    for qt in results[0]["per_question_type"]:
        out["per_question_type"][qt] = ms([metric_val(r["per_question_type"][qt]) for r in results])
    for tr, lvs in results[0]["aggregate"].items():
        for lv, ats in lvs.items():
            for at in ats:
                k = "f1" if at == "multi_label" else "accuracy"
                out["aggregate"][f"{tr}/{lv}/{at}"] = ms([r["aggregate"][tr][lv][at][k] for r in results])
    for name, sel in (("Jalur A (15 tipe)", lambda q: B.track_of(q) == "A"), ("Semua (22 tipe)", lambda q: True)):
        per_seed = [statistics.mean(metric_val(r["per_question_type"][q]) for q in r["per_question_type"] if sel(q))
                    for r in results]
        out["macro"][name] = ms([round(x, 4) for x in per_seed])
    json.dump(out, open(os.path.join(C.cache_dir(variant), "eval_test_seeds.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    return out


def correct(g, ans):
    if g["answer_type"] == "open_ended":
        return (ans[0].strip() if ans else "") == str(g["answers"][0]).strip()
    return set(ans) == set(g["answers"])


def compare(variant, preds):
    gold = json.load(open(B.gold_path("test"), encoding="utf-8"))
    T = json.load(open(os.path.join(B.CACHE_DIR, "template_pred_test_id.json"), encoding="utf-8"))
    L = json.load(open(os.path.join(B.CACHE_DIR, "baseline_pred_test_id.json"), encoding="utf-8"))
    out = {}
    for name, other in (("MangoVQA (template)", T), ("YOLO+LSTM (seed 42)", L)):
        grp = defaultdict(lambda: [0, 0, 0, 0])          # [keduanya benar, hanya lain, hanya CNN, keduanya salah]
        for g in gold:
            a, c = correct(g, other[str(g["question_id"])]), correct(g, preds[g["question_id"]])
            for k in ("Semua", f"Jalur {B.track_of(g['question_type'])}"):
                grp[k][0 if a and c else 1 if a else 2 if c else 3] += 1
        out[name] = {k: {"keduanya_benar": x[0], "hanya_pembanding_benar": x[1], "hanya_cnn_benar": x[2],
                         "keduanya_salah": x[3],
                         "p_mcnemar": binomtest(x[1], x[1] + x[2], 0.5).pvalue if x[1] + x[2] else 1.0}
                     for k, x in sorted(grp.items())}
    json.dump(out, open(os.path.join(C.cache_dir(variant), "compare_test.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="resnet50_frozen", choices=list(C.VARIANTS))
    a = ap.parse_args()
    results, main_preds = [], None
    for s in C.SEEDS:
        if os.path.exists(ckpt_path(a.variant, s)):
            r, p = run(a.variant, s); results.append(r)
            if s == C.SEED:
                main_preds = p
    summ = summarize(a.variant, results)
    print(f"varian {a.variant} | seed dievaluasi: {summ['seeds']}")
    for k, v in summ["aggregate"].items():
        print(f"  {k:32s} {v['mean']:.4f} ± {v['sd']:.4f}")
    for k, v in summ["macro"].items():
        print(f"  makro {k:24s} {v['mean']:.4f} ± {v['sd']:.4f}")
    if main_preds is not None:
        for name, grp in compare(a.variant, main_preds).items():
            s = grp["Semua"]
            print(f"  vs {name}: hanya pembanding benar {s['hanya_pembanding_benar']}, hanya CNN benar "
                  f"{s['hanya_cnn_benar']}, p = {s['p_mcnemar']:.2e}")


if __name__ == "__main__":
    main()
