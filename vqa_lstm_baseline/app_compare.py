"""
Aplikasi pembanding (Streamlit): MangoVQA (Template) vs Baseline YOLO+LSTM.

Untuk satu citra, kedua sistem memakai deteksi YOLO train16 yang SAMA. Daftar
pertanyaan diambil dari answer-bank mesin MangoVQA (vqa/vqa_engine.py); untuk
setiap pertanyaan ditampilkan jawaban Template, jawaban LSTM (+ skor), dan jawaban
emas (gold) bila citra berasal dari split test.

Jalankan:
    cd C:\\Users\\Lenovo\\Mango-YOLO
    streamlit run vqa_lstm_baseline/app_compare.py
"""
import json
import os
import sys

import cv2
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cfg                                     # noqa: E402
sys.path.insert(0, cfg.VQA_DIR)
import vqa_engine as E                         # noqa: E402
import extract_features as XF                  # noqa: E402
from build_vocab import load as load_vocab, tokenize   # noqa: E402
from model import VQALSTM                      # noqa: E402

DEFAULT_IMG = "808b0360-reject_9.jpg"


def load_lstm():
    v = load_vocab()
    ck = torch.load(os.path.join(cfg.CACHE_DIR, "model.pt"), map_location="cpu")
    m = VQALSTM(ck["n_words"], ck["n_oe"], ck["n_ml"]); m.load_state_dict(ck["state"]); m.eval()
    return m, v


@torch.no_grad()
def lstm_answer(model, vocab, sample, boxes):
    """Jawaban LSTM untuk satu sampel answer-bank, memakai kotak deteksi yang sama."""
    g = XF.global_vec(boxes)
    if sample["level"] == "local":
        box = next((b for b in boxes if b.get("obj") == sample["object_id"]), None)
        loc = XF.local_vec(box) if box is not None else XF.ZERO_LOCAL
    else:
        loc = XF.ZERO_LOCAL
    x = torch.tensor(np.concatenate([g, loc]), dtype=torch.float32)[None]
    ids = [vocab["word2idx"].get(t, 1) for t in tokenize(sample["question"])] or [1]
    lo, lm = model(torch.tensor([ids]), torch.tensor([len(ids)]), x)
    if cfg.head_of(sample["question_type"]) == "oe":
        inv = {i: a for a, i in vocab["oe2idx"].items()}
        p = torch.softmax(lo[0], 0); k = int(p.argmax())
        return [inv[k]], float(p[k])
    inv = {i: a for a, i in vocab["ml2idx"].items()}
    p = torch.sigmoid(lm[0])
    ans = [inv[j] for j in range(len(inv)) if p[j] > cfg.ML_THRESHOLD] or [inv[int(p.argmax())]]
    return ans, float(max(p[vocab["ml2idx"][a]] for a in ans))


def gold_lookup(img_name):
    gold = json.load(open(cfg.gold_path("test"), encoding="utf-8"))
    return [g for g in gold if g["image"] == img_name]


def match_gold(sample, golds):
    for g in golds:
        if g["question_type"] != sample["question_type"] or g["question"] != sample["question"]:
            continue
        if sample["level"] == "global":
            return g["answers"]
        if XF.iou(tuple(g["bbox"]), tuple(sample["bbox"])) >= cfg.MATCH_IOU:
            return g["answers"]
    return None


def same(a, b):
    return b is not None and set(map(str, a)) == set(map(str, b))


def run_ui():
    import streamlit as st
    st.set_page_config(page_title="MangoVQA vs YOLO+LSTM", layout="wide")
    st.title("MangoVQA (Template) vs Baseline YOLO+LSTM")
    st.caption("Kedua sistem memakai deteksi YOLOv11n train16 yang sama (conf 0,30 · imgsz 480). "
               "Perbedaan jawaban murni berasal dari lapisan penjawab.")

    @st.cache_resource
    def resources():
        return E.MangoVQAEngine(), *load_lstm()

    engine, model, vocab = resources()
    test_dir = os.path.join(cfg.IMAGES_DIR, "test")
    files = sorted(os.listdir(test_dir))
    st.sidebar.header("Masukan")
    name = st.sidebar.selectbox("Citra split test", files, index=files.index(DEFAULT_IMG))
    img = cv2.imread(os.path.join(test_dir, name))
    analysis = engine.analyze(img, lang="id", conf=cfg.PRED_CONF)   # T1+T2 (enrich kotak)
    golds = gold_lookup(name)

    c1, c2 = st.columns([1, 1.25])
    with c1:
        st.image(cv2.cvtColor(analysis.plot_bgr, cv2.COLOR_BGR2RGB),
                 caption=f"Deteksi YOLO train16 — {len(analysis.boxes)} objek", use_container_width=True)
    rows = []
    for s in analysis.answer_bank:
        la, lp = lstm_answer(model, vocab, s, analysis.boxes)
        g = match_gold(s, golds)
        rows.append({"Tipe": s["question_type"], "Objek": s["object_id"] or "—",
                     "Pertanyaan": s["question"],
                     "Gold": ", ".join(g) if g else "—",
                     "Template": ", ".join(s["answers"]), "T✓": "✓" if same(s["answers"], g) else "✗",
                     "YOLO+LSTM": ", ".join(la), "L✓": "✓" if same(la, g) else "✗",
                     "Skor LSTM": round(lp, 3)})
    with c2:
        idx = st.selectbox("Pilih pertanyaan", range(len(rows)),
                           format_func=lambda i: f"[{rows[i]['Tipe']}] {rows[i]['Pertanyaan']}")
        r = rows[idx]
        a, b, c = st.columns(3)
        a.metric("Gold", r["Gold"])
        b.metric("Template", r["Template"], "benar" if r["T✓"] == "✓" else "salah",
                 delta_color="normal" if r["T✓"] == "✓" else "inverse")
        c.metric("YOLO+LSTM", r["YOLO+LSTM"], "benar" if r["L✓"] == "✓" else "salah",
                 delta_color="normal" if r["L✓"] == "✓" else "inverse")
        st.caption(f"Skor keyakinan LSTM: {r['Skor LSTM']}")
        nt = sum(x["T✓"] == "✓" for x in rows); nl = sum(x["L✓"] == "✓" for x in rows)
        st.info(f"Seluruh soal citra ini: Template benar {nt}/{len(rows)} · YOLO+LSTM benar {nl}/{len(rows)}")
    st.subheader("Semua pertanyaan untuk citra ini")
    st.dataframe(rows, use_container_width=True, hide_index=True, height=520)


if __name__ == "__main__":
    run_ui()
