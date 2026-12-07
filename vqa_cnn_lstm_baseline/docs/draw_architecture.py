"""
Gambar rancangan (sebelum eksperimen) baseline CNN+LSTM standar — gaya ilmiah (serif, abu-abu).
  fig_arsitektur_cnn_lstm.png   arsitektur model CNN+LSTM
  fig_tiga_sistem.png           posisi tiga sistem yang dibandingkan (MangoVQA, YOLO+LSTM, CNN+LSTM)

Jalankan:  python docs/draw_architecture.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = os.path.dirname(os.path.abspath(__file__))
BLACK, DARK, MID, LIGHT, WHITE = "#000000", "#404040", "#8c8c8c", "#e6e6e6", "#ffffff"
plt.rcParams.update({"font.family": "Times New Roman", "mathtext.fontset": "stix"})


def box(ax, x, y, w, h, title, sub="", fc=WHITE, tsize=9.5, ssize=8, ls="-", lw=0.9):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="square,pad=0", fc=fc, ec=BLACK, lw=lw, ls=ls))
    if sub:
        ax.text(x + w / 2, y + h * 0.68, title, ha="center", va="center", fontsize=tsize, weight="bold")
        ax.text(x + w / 2, y + h * 0.30, sub, ha="center", va="center", fontsize=ssize, color=DARK,
                linespacing=1.2)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=tsize, linespacing=1.2)


def arrow(ax, x1, y1, x2, y2, ls="-"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=10,
                                 color=BLACK, lw=0.9, ls=ls))


def canvas(w, h):
    fig, ax = plt.subplots(figsize=(w, h), dpi=250)
    ax.set_xlim(0, w); ax.set_ylim(0, h); ax.axis("off")
    return fig, ax


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), bbox_inches="tight", facecolor="white", pad_inches=0.05)
    plt.close(fig)


# ---------------------------------------------------------------------------
def fig_arsitektur():
    fig, ax = canvas(11, 6.4)
    ax.text(0.1, 6.15, "(a) Enkoder visual CNN (menggantikan YOLO)", fontsize=10, style="italic")
    # gambar penuh
    box(ax, 0.1, 4.75, 1.45, 0.95, "Citra penuh $I$", "224 x 224")
    box(ax, 1.95, 4.75, 1.9, 0.95, "ResNet pralatih", "ImageNet", fc=LIGHT)
    box(ax, 4.25, 4.75, 1.55, 0.95, "Global avg. pool", "$\\mathbf{f}_{img}$ (2048 / 512)")
    arrow(ax, 1.55, 5.22, 1.95, 5.22); arrow(ax, 3.85, 5.22, 4.25, 5.22)
    # potongan mangga (soal lokal)
    box(ax, 0.1, 3.45, 1.45, 0.95, "Potongan mangga", "dari kotak gold\n(soal lokal)", ssize=7.5)
    box(ax, 1.95, 3.45, 1.9, 0.95, "ResNet yang sama", "bobot dibagi", fc=LIGHT)
    box(ax, 4.25, 3.45, 1.55, 0.95, "Global avg. pool", "$\\mathbf{f}_{crop}$ (2048 / 512)")
    arrow(ax, 1.55, 3.92, 1.95, 3.92); arrow(ax, 3.85, 3.92, 4.25, 3.92)
    box(ax, 4.25, 2.55, 1.55, 0.65, "Posisi kotak", "$\\mathbf{b}$ = (x, y, w, h)", ssize=7.5)
    ax.text(0.12, 3.25, "Soal global:\n$\\mathbf{f}_{crop}$ dan $\\mathbf{b}$ = 0", fontsize=8, color=DARK, va="top")
    # gabung visual
    box(ax, 6.25, 3.45, 1.7, 2.25, "Linear + ReLU",
        "$[\\mathbf{f}_{img};\\mathbf{f}_{crop};\\mathbf{b}]$\n$\\rightarrow\\ \\mathbf{v}\\in\\mathbb{R}^{128}$")
    arrow(ax, 5.8, 5.22, 6.25, 5.0); arrow(ax, 5.8, 3.92, 6.25, 4.2); arrow(ax, 5.8, 2.88, 6.25, 3.6)
    # varian CNN
    ax.add_patch(FancyBboxPatch((1.9, 2.35), 2.0, 0.95, boxstyle="square,pad=0", fc=WHITE, ec=MID, lw=0.7,
                                ls="--"))
    ax.text(2.9, 3.05, "Varian CNN (dipilih di val):", ha="center", fontsize=7.8, weight="bold")
    ax.text(2.9, 2.62, "V1: ResNet-50 beku\nV2: ResNet-18, blok akhir dilatih", ha="center", fontsize=7.6,
            color=DARK, linespacing=1.25)
    # pertanyaan
    ax.text(0.1, 1.75, "(b) Enkoder pertanyaan (identik dengan YOLO+LSTM)", fontsize=10, style="italic")
    xs = [0.1, 1.95, 4.25]
    q = [("Pertanyaan $Q$", ""), ("Tokenisasi + Embedding", "$|V|=55$, 128 dim/kata"),
         ("LSTM", "1 lapis, 128")]
    ws = [1.45, 1.9, 1.55]
    for (t, s), x, w in zip(q, xs, ws):
        box(ax, x, 0.55, w, 0.95, t, s, ssize=7.8)
    arrow(ax, 1.55, 1.02, 1.95, 1.02); arrow(ax, 3.85, 1.02, 4.25, 1.02)
    box(ax, 6.25, 0.55, 1.7, 0.95, "Vektor $\\mathbf{q}$", "$\\mathbf{q}\\in\\mathbb{R}^{128}$")
    arrow(ax, 5.8, 1.02, 6.25, 1.02)
    # fusi dan kepala
    ax.text(8.35, 6.15, "(c) Fusi & kepala (identik)", fontsize=10, style="italic")
    box(ax, 8.35, 3.0, 2.5, 1.0, "Fusi", "$[\\mathbf{q};\\mathbf{v};\\mathbf{q}\\odot\\mathbf{v}]\\in\\mathbb{R}^{384}$")
    arrow(ax, 7.95, 4.55, 9.6, 4.0)
    ax.plot([7.95, 8.15, 8.15], [1.02, 1.02, 3.5], color=BLACK, lw=0.9)
    arrow(ax, 8.15, 3.5, 8.35, 3.5)
    box(ax, 8.35, 1.6, 2.5, 1.0, "MLP bersama", "2 x (FC 256, ReLU, dropout 0,3)", ssize=7.6)
    arrow(ax, 9.6, 3.0, 9.6, 2.6)
    box(ax, 8.35, 0.3, 1.2, 0.95, "Kepala\ntunggal", "", tsize=8.5)
    box(ax, 9.65, 0.3, 1.2, 0.95, "Kepala\njamak", "", tsize=8.5)
    ax.text(8.95, 0.12, "softmax, 28", ha="center", fontsize=7.5, color=DARK)
    ax.text(10.25, 0.12, "sigmoid, 83", ha="center", fontsize=7.5, color=DARK)
    arrow(ax, 9.2, 1.6, 8.95, 1.25); arrow(ax, 10.0, 1.6, 10.25, 1.25)
    save(fig, "fig_arsitektur_cnn_lstm.png")


# ---------------------------------------------------------------------------
def fig_tiga_sistem():
    fig, ax = canvas(11, 4.6)
    cols = [("MangoVQA (usulan)", "YOLOv11n train16\n+ warna HSV", "Aturan / templat SNI\n(tanpa pelatihan)"),
            ("Baseline 1: YOLO+LSTM", "YOLOv11n train16\n+ warna HSV (SAMA)", "LSTM + fusi + 2 kepala\n(dilatih)"),
            ("Baseline 2: CNN+LSTM standar", "ResNet pralatih ImageNet\n(gambar penuh + potongan)",
             "LSTM + fusi + 2 kepala\n(SAMA dgn Baseline 1)")]
    for k, (title, eye, brain) in enumerate(cols):
        x = 0.2 + k * 3.65
        ax.text(x + 1.6, 4.35, title, ha="center", fontsize=10.5, weight="bold")
        box(ax, x, 3.1, 3.2, 0.95, "Masukan", "citra + pertanyaan (22 tipe, data sama)", ssize=7.8)
        box(ax, x, 1.75, 3.2, 1.0, "\"Mata\"", eye, fc=LIGHT if k < 2 else WHITE, ssize=7.8)
        box(ax, x, 0.4, 3.2, 1.0, "\"Otak penjawab\"", brain, fc=LIGHT if k > 0 else WHITE, ssize=7.8)
        arrow(ax, x + 1.6, 3.1, x + 1.6, 2.75); arrow(ax, x + 1.6, 1.75, x + 1.6, 1.4)
    ax.text(5.5, 0.08, "Kotak abu-abu yang sejajar = komponen yang SAMA.  MangoVQA vs Baseline 1 menguji cara "
            "menjawab;  Baseline 1 vs Baseline 2 menguji cara melihat.", ha="center", fontsize=8.2, color=DARK)
    save(fig, "fig_tiga_sistem.png")


if __name__ == "__main__":
    fig_arsitektur(); fig_tiga_sistem()
    print("OK ->", OUT)
