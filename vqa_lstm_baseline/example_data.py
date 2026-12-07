"""
Siapkan contoh nyata untuk laporan lengkap -> cache/report_example.json

  1. Satu soal grades_on_side dari TEST, ditelusuri langkah demi langkah:
     token pertanyaan, isi fitur visual yang tidak nol, dan 5 label jamak
     berskor tertinggi — untuk model akhir dan model v1 (concat, patience 6).
  2. Pola kesalahan grades_on_side per sisi (v1 vs model akhir).

Jalankan setelah evaluate.py:  python example_data.py
"""

import json
import os
from collections import Counter

import numpy as np
import torch

import cfg
from build_vocab import load as load_vocab, tokenize
from model import VQALSTM

C = cfg.CACHE_DIR
V1 = os.path.join(cfg.HERE, "cache_v1_concat_p6")

GRADE = ["Class 1", "Class 2", "Extra Class", "Reject"]
COLOR = ["Hijau", "Kuning kehijauan", "Kuning", "Oranye/Kemerahan", "Coklat (cacat)",
         "Hitam/Gelap (cacat)", "Abu-abu (cacat)"]   # urutan = cfg.COLOR_IDS


def feat_names():
    n = [f"jumlah grade {g}" for g in GRADE] + ["total mangga"]
    n += [f"jumlah warna {c}" for c in COLOR] + ["luas rata-rata", "luas maksimum"]
    n += ["proporsi posisi kiri", "proporsi posisi tengah", "proporsi posisi kanan"]
    n += [f"grade {g} di sisi kiri" for g in GRADE] + [f"grade {g} di sisi kanan" for g in GRADE]
    n += [f"grade×warna {g}×{c}" for g in GRADE for c in COLOR]
    n += [f"lokal: grade {g}" for g in GRADE] + [f"lokal: warna {c}" for c in COLOR]
    n += ["lokal: posisi kiri", "lokal: posisi tengah", "lokal: posisi kanan", "lokal: xc", "lokal: luas"]
    assert len(n) == cfg.VISUAL_DIM
    return n


def load_model(path, fusion):
    cfg.FUSION = fusion
    ck = torch.load(path, map_location="cpu")
    m = VQALSTM(ck["n_words"], ck["n_oe"], ck["n_ml"]); m.load_state_dict(ck["state"]); m.eval()
    return m


def main():
    v = load_vocab()
    ml_inv = {i: a for a, i in v["ml2idx"].items()}
    gold = {q["question_id"]: q for q in json.load(open(cfg.gold_path("test"), encoding="utf-8"))}
    f = np.load(os.path.join(C, "feat_test_id.npz"))
    feats = {int(q): x for q, x in zip(f["qids"], f["feats"])}
    p_new = {int(k): v for k, v in json.load(open(os.path.join(C, "baseline_pred_test_id.json"), encoding="utf-8")).items()}
    p_v1 = {int(k): v for k, v in json.load(open(os.path.join(V1, "baseline_pred_test_id.json"), encoding="utf-8")).items()}

    # --- pola kesalahan per sisi ---
    pat = {}
    for tag, P in (("v1", p_v1), ("akhir", p_new)):
        c = Counter()
        for qid, q in gold.items():
            if q["question_type"] != "grades_on_side":
                continue
            side = "kiri" if "kiri" in q["question"] else "kanan"
            ok = set(P[qid]) == set(q["answers"])
            c[(side, ok)] += 1
            if not ok and "Tidak ada" in P[qid] and len(P[qid]) > 1:
                c[(side, "kontradiksi")] += 1
        pat[tag] = {s: {"benar": c[(s, True)], "salah": c[(s, False)],
                        "kontradiksi": c[(s, "kontradiksi")]} for s in ("kiri", "kanan")}

    # --- pilih contoh: benar di model akhir, salah di v1, gambar 1 mangga ---
    ex_qid = None
    for qid, q in sorted(gold.items()):
        if (q["question_type"] == "grades_on_side" and "kanan" in q["question"]
                and set(p_new[qid]) == set(q["answers"]) and set(p_v1[qid]) != set(q["answers"])
                and feats[qid][4] == 1):
            ex_qid = qid; break
    q = gold[ex_qid]
    toks = tokenize(q["question"])
    ids = [v["word2idx"].get(t, 1) for t in toks]
    names = feat_names()
    x = feats[ex_qid]
    nz = [(names[i], round(float(x[i]), 3)) for i in range(len(x)) if abs(x[i]) > 1e-9]

    def top5(model):
        with torch.no_grad():
            _lo, lm = model(torch.tensor([ids]), torch.tensor([len(ids)]),
                            torch.tensor(x, dtype=torch.float32)[None])
        pr = torch.sigmoid(lm[0])
        idx = pr.argsort(descending=True)[:5]
        return [(ml_inv[int(i)], round(float(pr[i]), 3)) for i in idx]

    m_new = load_model(os.path.join(C, "model.pt"), "concat_mul")
    m_v1 = load_model(os.path.join(V1, "model.pt"), "concat")
    cfg.FUSION = "concat_mul"
    out = {"example": {"qid": ex_qid, "image": q["image"], "question": q["question"],
                       "gold": q["answers"], "tokens": toks, "token_ids": ids,
                       "nonzero_features": nz, "top5_final": top5(m_new), "top5_v1": top5(m_v1),
                       "pred_final": p_new[ex_qid], "pred_v1": p_v1[ex_qid]},
           "side_patterns": pat}
    with open(os.path.join(C, "report_example.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
