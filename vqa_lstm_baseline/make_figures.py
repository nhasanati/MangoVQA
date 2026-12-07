"""
Gambar bergaya ilmiah (serif, skala abu-abu) untuk laporan lengkap -> cache/
  fig_metodologi.png        tahapan metodologi penelitian
  fig_arsitektur.png        arsitektur model baseline YOLO+LSTM
  fig_flowchart_uji.png     flowchart algoritma pengujian (per citra & per soal)
  fig_output_citra.png      contoh output: citra test + kotak deteksi YOLO train16
  fig_kurva_latih.png       kurva pelatihan (loss latih/val, akurasi & F1 val)
  fig_cm_object_grade.png   confusion matrix grade per mangga (Template vs LSTM)
  fig_cm_count_total.png    confusion matrix jumlah mangga (Template vs LSTM)
  fig_app.png               tangkapan layar aplikasi pembanding (dipotong)
  output_example.json       soal-jawaban terpilih untuk citra contoh

Jalankan:  python make_figures.py
"""

import json
import os

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon

import cfg

C = cfg.CACHE_DIR
BLACK, DARK, MID, LIGHT, WHITE = "#000000", "#404040", "#8c8c8c", "#e6e6e6", "#ffffff"
plt.rcParams.update({"font.family": "Times New Roman", "mathtext.fontset": "stix",
                     "axes.edgecolor": BLACK, "axes.linewidth": 0.8})


def box(ax, x, y, w, h, title, sub="", fc=WHITE, tsize=9.5, ssize=8, rounded=False, lw=0.9):
    style = "round,pad=0.02,rounding_size=0.12" if rounded else "square,pad=0.0"
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=style, fc=fc, ec=BLACK, lw=lw))
    if sub:
        ax.text(x + w / 2, y + h * 0.68, title, ha="center", va="center", fontsize=tsize, weight="bold")
        ax.text(x + w / 2, y + h * 0.32, sub, ha="center", va="center", fontsize=ssize,
                color=DARK, linespacing=1.2)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=tsize,
                linespacing=1.2)


def diamond(ax, cx, cy, w, h, text, size=8.5):
    ax.add_patch(Polygon([(cx, cy + h / 2), (cx + w / 2, cy), (cx, cy - h / 2), (cx - w / 2, cy)],
                         closed=True, fc=WHITE, ec=BLACK, lw=0.9))
    ax.text(cx, cy, text, ha="center", va="center", fontsize=size, linespacing=1.15)


def para_box(ax, x, y, w, h, text, size=8.5):
    sk = 0.18
    ax.add_patch(Polygon([(x + sk, y + h), (x + w, y + h), (x + w - sk, y), (x, y)],
                         closed=True, fc=LIGHT, ec=BLACK, lw=0.9))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, linespacing=1.15)


def arrow(ax, x1, y1, x2, y2, rad=0.0, label=None, lpos=(0, 0)):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=10,
                                 color=BLACK, lw=0.9, connectionstyle=f"arc3,rad={rad}"))
    if label:
        ax.text((x1 + x2) / 2 + lpos[0], (y1 + y2) / 2 + lpos[1], label, fontsize=8, style="italic")


def poly_arrow(ax, pts, label=None, lpos=None):
    for (x1, y1), (x2, y2) in zip(pts[:-2], pts[1:-1]):
        ax.plot([x1, x2], [y1, y2], color=BLACK, lw=0.9)
    arrow(ax, *pts[-2], *pts[-1])
    if label:
        ax.text(*lpos, label, fontsize=8, style="italic")


def canvas(w, h):
    fig, ax = plt.subplots(figsize=(w, h), dpi=250)
    ax.set_xlim(0, w); ax.set_ylim(0, h); ax.axis("off")
    return fig, ax


def save(fig, name):
    fig.savefig(os.path.join(C, name), bbox_inches="tight", facecolor="white", pad_inches=0.05)
    plt.close(fig)


# ---------------------------------------------------------------------------
def fig_metodologi():
    fig, ax = canvas(9.2, 7.4)
    stages = [
        ("Tahap 1. Persiapan data", [("Dataset MangoVQA", "citra 327 / 70 / 71\nQA 22 tipe (ID)"),
                                     ("Pemeriksaan data", "tumpang tindih nama & hash\nsplit = nama folder"),
                                     ("Deteksi objek", "YOLOv11n train16 (beku)\natribut warna HSV")]),
        ("Tahap 2. Representasi", [("Fitur visual", "vektor 69 dimensi\n(global 53 + lokal 16)"),
                                   ("Representasi teks", "tokenisasi, kosakata 55\nindeks kata"),
                                   ("Kosakata jawaban", "28 jawaban tunggal\n83 label jamak")]),
        ("Tahap 3. Pelatihan", [("Pelatihan model", "split train (12.530 soal)\nAdam, loss masking"),
                                ("Pemilihan setelan", "split val saja\n4 varian, early stopping"),
                                ("Replikasi", "5 seed\n(42, 1, 2, 3, 4)")]),
        ("Tahap 4. Pengujian", [("Inferensi baseline", "split test (2.554 soal)\n71 citra"),
                                ("Pembanding", "Template MangoVQA\ndeteksi yang sama"),
                                ("Evaluasi", "Akurasi, P/R/F1, subset-EM\nJalur A / B / C")]),
        ("Tahap 5. Analisis", [("Uji signifikansi", "McNemar per soal\nbootstrap per citra"),
                               ("Analisis galat", "per tipe, confusion matrix\npola kesalahan"),
                               ("Pelaporan", "tabel, gambar,\nteks naskah")]),
    ]
    y = 6.2
    for k, (title, items) in enumerate(stages):
        ax.add_patch(FancyBboxPatch((0.05, y - 0.08), 9.05, 1.22, boxstyle="square,pad=0",
                                    fc=LIGHT if k % 2 == 0 else WHITE, ec=MID, lw=0.6, ls="--"))
        ax.text(0.15, y + 0.55, title, fontsize=9.5, weight="bold", rotation=0, va="center")
        for i, (t, s) in enumerate(items):
            x = 2.05 + i * 2.35
            box(ax, x, y, 2.05, 1.05, t, s, ssize=7.8)
            if i:
                arrow(ax, x - 0.3, y + 0.52, x - 0.01, y + 0.52)
        if k < len(stages) - 1:
            arrow(ax, 7.75, y - 0.02, 3.07, y - 0.34, rad=0.0)
        y -= 1.5
    save(fig, "fig_metodologi.png")


# ---------------------------------------------------------------------------
def fig_arsitektur():
    fig, ax = canvas(10, 5.0)
    ax.text(0.1, 4.75, "(a) Enkoder visual (identik dengan MangoVQA)", fontsize=9.5, style="italic")
    vis = [("Citra $I$", ""), ("YOLOv11n", "train16, beku"), ("Atribut HSV", "color.py"),
           ("Vektor visual", "$\\mathbf{x}\\in\\mathbb{R}^{69}$"),
           ("Linear + ReLU", "$\\mathbf{v}\\in\\mathbb{R}^{128}$")]
    ques = [("Pertanyaan $Q$", ""), ("Tokenisasi", "$|V|=55$"), ("Embedding", "$\\mathbb{R}^{128}$/kata"),
            ("LSTM", "1 lapis, 128"), ("Vektor $\\mathbf{q}$","$\\mathbf{q}\\in\\mathbb{R}^{128}$")]
    xs = [0.1, 1.65, 3.2, 4.75, 6.3]; w = 1.3
    for (t, s), x in zip(vis, xs):
        box(ax, x, 3.6, w, 0.95, t, s)
    for i in range(1, 5):
        arrow(ax, xs[i - 1] + w, 4.07, xs[i], 4.07)
    ax.text(0.1, 2.95, "(b) Enkoder pertanyaan", fontsize=9.5, style="italic")
    for (t, s), x in zip(ques, xs):
        box(ax, x, 1.8, w, 0.95, t, s)
    for i in range(1, 5):
        arrow(ax, xs[i - 1] + w, 2.27, xs[i], 2.27)
    ax.text(7.95, 4.75, "(c) Fusi dan kepala jawaban", fontsize=9.5, style="italic")
    box(ax, 7.95, 2.75, 1.9, 1.0, "Fusi", "$[\\mathbf{q};\\mathbf{v};\\mathbf{q}\\odot\\mathbf{v}]\\in\\mathbb{R}^{384}$")
    arrow(ax, 7.6, 4.07, 8.3, 3.75)
    arrow(ax, 7.6, 2.27, 8.3, 2.75)
    box(ax, 7.95, 1.3, 1.9, 1.05, "MLP bersama", "2 x (FC 256, ReLU,\ndropout 0,3)", ssize=7.8)
    arrow(ax, 8.9, 2.75, 8.9, 2.35)
    box(ax, 6.3, 0.05, 1.75, 0.85, "Kepala tunggal", "softmax, 28 kelas", ssize=7.8)
    box(ax, 8.2, 0.05, 1.65, 0.85, "Kepala jamak", "sigmoid, 83 label", ssize=7.8)
    arrow(ax, 8.4, 1.3, 7.4, 0.9)
    arrow(ax, 9.0, 1.3, 9.0, 0.9)
    ax.text(0.1, 0.72, "Pemilihan kepala: berdasarkan tipe pertanyaan.", fontsize=8.5)
    ax.text(0.1, 0.42, "Loss: $\\mathcal{L}=\\mathcal{L}_{CE}^{tunggal}+\\mathcal{L}_{BCE}^{jamak}$ (loss masking).",
            fontsize=8.5)
    ax.text(0.1, 0.12, "Keluaran jamak: label dengan $\\sigma(z)>0{,}5$ (bila kosong: top-1).", fontsize=8.5)
    save(fig, "fig_arsitektur.png")


# ---------------------------------------------------------------------------
def fig_flowchart_uji():
    fig, ax = canvas(8.8, 12.0)
    ax.set_xlim(-0.5, 8.8)
    cx = 3.2; W = 3.6
    box(ax, cx - 1.1, 11.4, 2.2, 0.5, "Mulai", rounded=True)
    para_box(ax, cx - 1.9, 10.2, 3.8, 0.6, "Muat model LSTM, kosakata,\ndetektor YOLO train16")
    arrow(ax, cx, 11.4, cx, 10.8)
    arrow(ax, cx, 10.2, cx, 9.5)
    diamond(ax, cx, 9.05, 2.9, 0.9, "Masih ada citra\ntest?")
    box(ax, cx - W / 2, 7.75, W, 0.7, "Deteksi YOLO: kotak + grade\n(conf 0,30; imgsz 480; NMS 0,55)")
    arrow(ax, cx, 8.6, cx, 8.45, label="ya", lpos=(0.08, 0))
    box(ax, cx - W / 2, 6.8, W, 0.65, "Ekstrak warna HSV; bentuk\nvektor global (53)")
    arrow(ax, cx, 7.75, cx, 7.45)
    diamond(ax, cx, 6.05, 2.9, 0.85, "Masih ada soal\nuntuk citra ini?")
    arrow(ax, cx, 6.8, cx, 6.48)
    box(ax, cx - W / 2, 4.85, W, 0.6, "Tokenisasi pertanyaan -> indeks kata")
    arrow(ax, cx, 5.62, cx, 5.45, label="ya", lpos=(0.08, 0))
    diamond(ax, cx, 4.1, 2.9, 0.85, "Soal lokal?")
    arrow(ax, cx, 4.85, cx, 4.53)
    box(ax, 5.55, 3.72, 2.9, 0.76, "Cocokkan objek gold ke kotak\nprediksi (IoU >= 0,5); gagal =\nfitur lokal nol (missed)", tsize=8.2)
    arrow(ax, cx + 1.45, 4.1, 5.55, 4.1, label="ya", lpos=(-0.2, 0.08))
    box(ax, cx - W / 2, 2.95, W, 0.6, "Maju LSTM + fusi + MLP -> logit")
    arrow(ax, cx, 3.67, cx, 3.55, label="tidak", lpos=(0.08, -0.05))
    poly_arrow(ax, [(7.0, 3.72), (7.0, 3.25), (cx + W / 2, 3.25)])
    diamond(ax, cx, 2.2, 2.9, 0.8, "Kepala untuk\ntipe soal?")
    arrow(ax, cx, 2.95, cx, 2.6)
    box(ax, 0.05, 1.15, 2.2, 0.62, "Tunggal: argmax\nsoftmax", tsize=8.5)
    box(ax, 4.15, 1.15, 2.6, 0.62, "Jamak: label sigmoid > 0,5\n(kosong -> top-1)", tsize=8.5)
    poly_arrow(ax, [(cx - 1.45, 2.2), (1.15, 2.2), (1.15, 1.77)], "tunggal", (1.25, 2.28))
    poly_arrow(ax, [(cx + 1.45, 2.2), (5.45, 2.2), (5.45, 1.77)], "jamak", (4.75, 2.28))
    box(ax, cx - W / 2, 0.2, W, 0.6, "Bandingkan dengan gold;\nakumulasi metrik per tipe & jalur")
    poly_arrow(ax, [(1.15, 1.15), (1.15, 0.95), (cx - 0.3, 0.95), (cx - 0.3, 0.8)])
    poly_arrow(ax, [(5.45, 1.15), (5.45, 0.95), (cx + 0.3, 0.95), (cx + 0.3, 0.8)])
    # soal berikutnya (lajur kiri)
    poly_arrow(ax, [(cx - W / 2, 0.5), (-0.3, 0.5), (-0.3, 6.05), (cx - 1.45, 6.05)])
    # soal habis -> citra berikutnya (lajur kanan, bergabung di atas diamond citra)
    pts = [(cx + 1.45, 6.05), (8.4, 6.05), (8.4, 9.8), (cx, 9.8)]
    for (x1, y1), (x2, y2) in zip(pts[:-1], pts[1:]):
        ax.plot([x1, x2], [y1, y2], color=BLACK, lw=0.9)
    ax.plot(cx, 9.8, "o", color=BLACK, ms=3)
    ax.text(4.75, 6.13, "tidak", fontsize=8, style="italic")
    # citra habis -> agregasi -> selesai
    box(ax, 5.0, 8.72, 2.9, 0.66, "Agregasi: akurasi, P/R/F1,\nsubset-EM per jalur; simpan JSON", tsize=8.5)
    arrow(ax, cx + 1.45, 9.05, 5.0, 9.05, label="tidak", lpos=(-0.25, 0.08))
    box(ax, 5.85, 7.85, 1.2, 0.45, "Selesai", rounded=True, tsize=9)
    arrow(ax, 6.45, 8.72, 6.45, 8.3)
    save(fig, "fig_flowchart_uji.png")


# ---------------------------------------------------------------------------
OUT_IMG = "808b0360-reject_9.jpg"
OUT_QIDS = [1525, 1532, 1535, 1539, 1548, 1540, 1550, 1551, 1553, 1556, 1557, 1558]


def load_preds():
    gold = {q["question_id"]: q for q in json.load(open(cfg.gold_path("test"), encoding="utf-8"))}
    T = json.load(open(os.path.join(C, "template_pred_test_id.json"), encoding="utf-8"))
    L = json.load(open(os.path.join(C, "baseline_pred_test_id.json"), encoding="utf-8"))
    return gold, T, L


def ok(q, a):
    if q["answer_type"] == "open_ended":
        return (a[0].strip() if a else "") == str(q["answers"][0])
    return set(a) == set(q["answers"])


def fig_output():
    from ultralytics import YOLO
    import extract_features as XF
    path = os.path.join(cfg.IMAGES_DIR, "test", OUT_IMG)
    img = cv2.imread(path)
    boxes = XF.enrich(XF.predict_boxes(YOLO(cfg.MODEL_YOLO), path), img)
    gold, T, L = load_preds()
    loc = {}
    for q in gold.values():
        if q["image"] == OUT_IMG and q["object_id"] and q["object_id"] not in loc:
            loc[q["object_id"]] = q["bbox"]
    h, w = img.shape[:2]
    fig, ax = plt.subplots(figsize=(5.2, 5.2 * h / w), dpi=250)
    ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)); ax.axis("off")
    names = {0: "Class 1", 1: "Class 2", 2: "Extra Class", 3: "Reject"}
    for b in boxes:
        xc, yc, bw, bh = b["bbox"]
        x0, y0 = (xc - bw / 2) * w, (yc - bh / 2) * h
        ax.add_patch(plt.Rectangle((x0, y0), bw * w, bh * h, fill=False, ec="white", lw=3.2))
        ax.add_patch(plt.Rectangle((x0, y0), bw * w, bh * h, fill=False, ec="black", lw=1.4))
        oid = min(loc, key=lambda k: abs(loc[k][0] - xc) + abs(loc[k][1] - yc))
        ax.text(x0 + 5, y0 + 5, f"{oid}: {names[b['cls']]}", fontsize=8, va="top",
                bbox=dict(fc="white", ec="black", lw=0.6, pad=1.5))
    save(fig, "fig_output_citra.png")
    rows = []
    for qid in OUT_QIDS:
        q = gold[qid]; t = T[str(qid)]; l = L[str(qid)]
        rows.append({"qid": qid, "type": q["question_type"], "obj": q["object_id"], "question": q["question"],
                     "gold": q["answers"], "tmpl": t, "lstm": l, "tmpl_ok": ok(q, t), "lstm_ok": ok(q, l)})
    allq = [q for q in gold.values() if q["image"] == OUT_IMG]
    summ = {"n": len(allq), "tmpl_ok": sum(ok(q, T[str(q["question_id"])]) for q in allq),
            "lstm_ok": sum(ok(q, L[str(q["question_id"])]) for q in allq),
            "n_boxes": len(boxes), "image": OUT_IMG}
    json.dump({"rows": rows, "summary": summ}, open(os.path.join(C, "output_example.json"), "w",
                                                     encoding="utf-8"), ensure_ascii=False, indent=2)


# ---------------------------------------------------------------------------
def fig_kurva():
    rer = os.path.join(C, "rerun_valloss", "trainlog_seed42.json")
    main = json.load(open(rer if os.path.exists(rer) else os.path.join(C, "trainlog_seed42.json")))
    logs = [json.load(open(os.path.join(C, f"trainlog_seed{s}.json"))) for s in cfg.SEEDS]
    fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.2), dpi=250)
    H = main["history"]; ep = [h["epoch"] for h in H]
    ax = axs[0]
    ax.plot(ep, [h["loss"] for h in H], color=BLACK, lw=1.2, label="loss latih")
    if "val_loss" in H[0]:
        ax.plot(ep, [h["val_loss"] for h in H], color=BLACK, lw=1.2, ls="--", label="loss validasi")
    ax.axvline(main["best_epoch"], color=MID, lw=0.8, ls=":")
    ax.set_title("(a) Loss (seed 42)", fontsize=10); ax.set_xlabel("Epoch"); ax.set_ylabel("Loss")
    ax.legend(frameon=False, fontsize=8.5)
    styles = ["-", "--", "-.", ":", (0, (5, 1))]
    for k, (key, title) in enumerate((("val_oe_acc", "(b) Akurasi validasi (jawaban tunggal)"),
                                      ("val_ml_f1", "(c) F1 validasi (jawaban jamak)"))):
        ax = axs[k + 1]
        for lg, st in zip(logs, styles):
            hh = lg["history"]
            ax.plot([h["epoch"] for h in hh], [h[key] for h in hh], color=BLACK if lg["seed"] == 42 else DARK,
                    lw=1.0, ls=st, label=f"seed {lg['seed']}")
        ax.set_title(title, fontsize=10); ax.set_xlabel("Epoch")
        ax.set_ylim(0.85 if key == "val_oe_acc" else 0.3, 0.96 if key == "val_oe_acc" else 0.9)
    axs[2].legend(frameon=False, fontsize=7.5, loc="lower right")
    for a in axs:
        a.tick_params(labelsize=8.5); a.spines["top"].set_visible(False); a.spines["right"].set_visible(False)
    fig.tight_layout()
    save(fig, "fig_kurva_latih.png")


def cm_plot(pairs_t, pairs_l, labels, title, name, xlab="Prediksi", accs=None):
    fig, axs = plt.subplots(1, 2, figsize=(9.4, 4.0), dpi=250)
    idx = {l: i for i, l in enumerate(labels)}
    for k_, (ax, pairs, ttl) in enumerate(((axs[0], pairs_t, "(a) Template MangoVQA"), (axs[1], pairs_l, "(b) Baseline YOLO+LSTM"))):
        M = np.zeros((len(labels), len(labels)), dtype=int)
        for g, p in pairs:
            M[idx[g], idx.get(p, len(labels) - 1)] += 1
        ax.imshow(M, cmap="Greys", vmin=0, vmax=max(M.max(), 1) * 1.25)
        for i in range(len(labels)):
            for j in range(len(labels)):
                if M[i, j]:
                    ax.text(j, i, str(M[i, j]), ha="center", va="center", fontsize=9,
                            color="white" if M[i, j] > M.max() * 0.6 else "black")
        ax.set_xticks(range(len(labels))); ax.set_yticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=8.5); ax.set_yticklabels(labels, fontsize=8.5)
        ax.set_xlabel(xlab, fontsize=9); ax.set_ylabel("Gold", fontsize=9)
        acc = accs[k_] if accs else np.trace(M) / M.sum()
        lab_ = "akurasi (nilai persis)" if accs else "akurasi"
        ax.set_title(f"{ttl}\n{lab_} = {acc:.3f}".replace(".", ","), fontsize=10)
    fig.suptitle(title, fontsize=10.5, y=1.02)
    fig.tight_layout()
    save(fig, name)


def fig_confusion():
    gold, T, L = load_preds()
    grades = ["Extra Class", "Class 1", "Class 2", "Reject", "(tak terdeteksi / lain)"]
    pt, pl = [], []
    for q in gold.values():
        if q["question_type"] == "object_grade":
            g = q["answers"][0]; t = T[str(q["question_id"])]; l = L[str(q["question_id"])]
            pt.append((g, t[0] if t else grades[-1])); pl.append((g, l[0] if l else grades[-1]))
    cm_plot(pt, pl, grades, "Confusion matrix grade per mangga (object_grade, n = 85)", "fig_cm_object_grade.png")

    def bucket(a):
        try:
            n = int(a)
        except (ValueError, TypeError):
            return "lain"
        return str(n) if n <= 3 else "4-10" if n <= 10 else ">10"
    labs = ["1", "2", "3", "4-10", ">10", "lain"]
    pt, pl, et, el = [], [], [], []
    for q in gold.values():
        if q["question_type"] == "count_total":
            g0 = q["answers"][0]; t = T[str(q["question_id"])]; l = L[str(q["question_id"])]
            g = bucket(g0)
            pt.append((g, bucket(t[0] if t else None))); pl.append((g, bucket(l[0] if l else None)))
            et.append(bool(t) and t[0] == g0); el.append(bool(l) and l[0] == g0)
    cm_plot(pt, pl, labs, "Confusion matrix jumlah mangga (count_total, n = 71; sel dikelompokkan)",
            "fig_cm_count_total.png", xlab="Prediksi jumlah", accs=(sum(et) / len(et), sum(el) / len(el)))


def fig_app():
    src = os.path.join(os.environ.get("SCRATCH", ""), "app.png")
    if not os.path.exists(src):
        return
    im = cv2.imread(src)
    rows = np.where((im < 245).any(axis=2).any(axis=1))[0]
    im = im[:min(im.shape[0], rows.max() + 30)]
    cv2.imwrite(os.path.join(C, "fig_app.png"), im)


if __name__ == "__main__":
    import sys
    which = sys.argv[1:] or ["metodologi", "arsitektur", "flowchart", "output", "kurva", "confusion", "app"]
    for w in which:
        {"metodologi": fig_metodologi, "arsitektur": fig_arsitektur, "flowchart": fig_flowchart_uji,
         "output": fig_output, "kurva": fig_kurva, "confusion": fig_confusion, "app": fig_app}[w]()
    print("OK", which)
