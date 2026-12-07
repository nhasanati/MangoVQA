"""
Konfigurasi baseline CNN+LSTM standar (Baseline 2) untuk Paper 3 MangoVQA.

Hanya "mata" yang berbeda dari Baseline 1 (YOLO+LSTM): ResNet pralatih ImageNet membaca
gambar penuh + potongan mangga (kotak gold, soal lokal) + 4 angka posisi kotak.
Enkoder pertanyaan, fusi, kepala, kosakata, split, dan metrik IDENTIK dengan Baseline 1 —
diambil (dibaca saja) dari ..\\vqa_lstm_baseline, yang tidak diubah.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BASE1_DIR = os.path.join(os.path.dirname(HERE), "vqa_lstm_baseline")
sys.path.insert(1, BASE1_DIR)            # sesudah folder ini -> modul kita didahulukan
import cfg as B                          # noqa: E402  (konfigurasi Baseline 1, hanya dibaca)

CACHE_ROOT = os.path.join(HERE, "cache")
RUNS_ROOT = os.path.join(HERE, "runs")

# Varian "mata" CNN. dim = panjang vektor ciri setelah global average pooling.
VARIANTS = {
    "resnet50_frozen": {"arch": "resnet50", "dim": 2048, "finetune": False},
    "resnet18_ft":     {"arch": "resnet18", "dim": 512,  "finetune": True},
    "vgg16_frozen":    {"arch": "vgg16",    "dim": 4096, "finetune": False},
}
IMG_SIZE = 224
MEAN = (0.485, 0.456, 0.406)               # normalisasi ImageNet
STD = (0.229, 0.224, 0.225)
BOX_DIM = 4                                # (xc, yc, w, h) ternormalisasi 0-1

# Hyperparameter — SAMA dengan Baseline 1 versi akhir (dipilih di val)
EMB_DIM, LSTM_HID, FUSION_HID, DROPOUT = B.EMB_DIM, B.LSTM_HID, B.FUSION_HID, B.DROPOUT
BATCH_SIZE, EPOCHS, LR, WEIGHT_DECAY, PATIENCE = B.BATCH_SIZE, B.EPOCHS, B.LR, B.WEIGHT_DECAY, B.PATIENCE
ML_THRESHOLD, SEED, SEEDS = B.ML_THRESHOLD, B.SEED, B.SEEDS


def vdim(variant):
    """Panjang vektor visual: [f_img ; f_crop ; b]."""
    d = VARIANTS[variant]["dim"]
    return d + d + BOX_DIM


def cache_dir(variant):
    p = os.path.join(CACHE_ROOT, variant)
    os.makedirs(p, exist_ok=True)
    return p
