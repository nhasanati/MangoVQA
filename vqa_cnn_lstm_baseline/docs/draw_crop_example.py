"""Ilustrasi 'gambar penuh' vs 'potongan mangga' (crop) untuk soal lokal -> docs/fig_potongan.png"""
import json, os
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = r"C:\Users\Lenovo\Mango-YOLO"
IMG = "808b0360-reject_9.jpg"
plt.rcParams.update({"font.family": "Times New Roman"})
gold = json.load(open(os.path.join(ROOT, "data", "vqa", "vqa_test_id.json"), encoding="utf-8"))
boxes = {}
for q in gold:
    if q["image"] == IMG and q["object_id"] and q["object_id"] not in boxes:
        boxes[q["object_id"]] = q["bbox"]
img = cv2.cvtColor(cv2.imread(os.path.join(ROOT, "data", "4-class", "images", "test", IMG)), cv2.COLOR_BGR2RGB)
H, W = img.shape[:2]
objs = sorted(boxes)
fig = plt.figure(figsize=(11, 4.3), dpi=220)
ax = fig.add_axes([0.0, 0.08, 0.36, 0.82]); ax.imshow(img); ax.axis("off")
ax.set_title("(a) Gambar penuh (dibaca untuk SEMUA soal)", fontsize=10)
for o in objs:
    xc, yc, bw, bh = boxes[o]
    x0, y0 = (xc - bw / 2) * W, (yc - bh / 2) * H
    ax.add_patch(plt.Rectangle((x0, y0), bw * W, bh * H, fill=False, ec="black", lw=1.6, ls="--"))
    ax.text(x0 + 4, y0 + 4, o, fontsize=8, va="top", bbox=dict(fc="white", ec="black", lw=0.5, pad=1.2))
for k, o in enumerate(objs):
    xc, yc, bw, bh = boxes[o]
    x0, y0, x1, y1 = [int(v) for v in ((xc - bw / 2) * W, (yc - bh / 2) * H, (xc + bw / 2) * W, (yc + bh / 2) * H)]
    crop = cv2.resize(img[max(0, y0):y1, max(0, x0):x1], (224, 224))
    a = fig.add_axes([0.40 + k * 0.2, 0.30, 0.18, 0.55]); a.imshow(crop); a.set_xticks([]); a.set_yticks([])
    a.set_title(f"(b{k+1}) Potongan {o}", fontsize=9.5)
    a.text(0.5, -0.1, f"posisi kotak b = ({xc:.2f}, {yc:.2f}, {bw:.2f}, {bh:.2f})", transform=a.transAxes,
           ha="center", va="top", fontsize=7.8)
    a.text(0.5, -0.24, f"\u201cApa grade mutu mangga ini?\u201d ({o})", transform=a.transAxes, ha="center",
           va="top", fontsize=7.8, style="italic")
fig.text(0.40, 0.03, "Soal global (mis. \u201cBerapa jumlah mangga?\u201d): hanya gambar penuh; potongan & posisi diisi nol.",
         fontsize=8.5)
fig.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fig_potongan.png"), facecolor="white",
            bbox_inches="tight")
print(boxes)
