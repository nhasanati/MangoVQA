"""
Konfigurasi terpusat untuk BASELINE VQA YOLO+LSTM.

Baseline ini adalah PEMBANDING (learned encoder) untuk metode template rule-based
di paper MangoVQA. Kode di folder ini TIDAK mengubah apa pun di vqa/ — hanya
membaca/mengimpor color.py & eval metric agar fitur visual + metrik IDENTIK
(perbandingan adil: yang dibandingkan murni "template vs LSTM").

Semua path absolut supaya bisa dijalankan dari mana saja.
"""

import os

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
MANGO_ROOT = r"C:\Users\Lenovo\Mango-YOLO"
VQA_DIR    = os.path.join(MANGO_ROOT, "vqa")               # kode template lama (di-import, tak diubah)
DATA_VQA   = os.path.join(MANGO_ROOT, "data", "vqa")       # file vqa_{split}_{lang}.json
DATA_ROOT  = os.path.join(MANGO_ROOT, "data", "4-class")   # images/{split}/*.jpg
IMAGES_DIR = os.path.join(DATA_ROOT, "images")

HERE       = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR  = os.path.join(HERE, "cache")
VOCAB_PATH = os.path.join(CACHE_DIR, "vocab.json")

MODEL_YOLO = r"C:\Users\Lenovo\yolo-project\yolov8-live\runs\detect\train16\weights\best.pt"

# ---------------------------------------------------------------------------
# Setelan inferensi YOLO — HARUS sama dengan vqa/eval_vqa.py (fair!)
# ---------------------------------------------------------------------------
PRED_CONF     = 0.30
PRED_IMGSZ    = 480
PRED_NMS_IOU  = 0.55
PRED_AGNOSTIC = True
PRED_MAX_DET  = 300
MATCH_IOU     = 0.50      # cocokkan objek lokal gold<->prediksi (sama dgn eval)

# ---------------------------------------------------------------------------
# Bahasa & split
# ---------------------------------------------------------------------------
LANG   = "id"
SPLITS = ["train", "val", "test"]

# ---------------------------------------------------------------------------
# Ruang fitur visual (dari box hasil enrichment: cls, color, xc, area)
# Urutan grade mengikuti vqa/config.CLASS_NAMES: {0:Class1,1:Class2,2:Extra,3:Reject}
# Urutan warna mengikuti vqa/color.COLOR_ORDER (7 warna).
# ---------------------------------------------------------------------------
GRADE_IDS = [0, 1, 2, 3]                                    # Class1, Class2, Extra, Reject
COLOR_IDS = ["green", "yellow_green", "yellow", "orange_red", "coklat", "hitam", "abu"]

# Vektor GLOBAL (agregasi semua box) : counts grade(4) + total(1) + counts warna(7)
#                                      + area mean/max(2) + posisi frac L/C/R(3)
#                                      + grade counts per-SISI kiri(4) + kanan(4)
#                                      + hitungan gabungan grade×warna (4×7=28) = 53
#   Bagian per-sisi (batas xc<0.5 kiri, >=0.5 kanan — SAMA dgn generate_vqa
#   grades_on_side) memberi baseline info sisi×grade agar 'grades_on_side' FAIR.
#   Bagian grade×warna (ditambah 23 Sep 2026 utk dataset 22 tipe) memberi info
#   pasangan grade-warna per mangga agar 'grade_color_global' FAIR.
# Vektor LOKAL (per objek)           : onehot grade(4) + onehot warna(7)
#                                      + posisi onehot L/C/R(3) + xc(1) + area(1) = 16
# Vektor visual final = concat(GLOBAL 53, LOKAL 16) = 69.
#   - pertanyaan global : bagian lokal = nol.
#   - pertanyaan lokal  : dua bagian terisi (objek + konteks global).
SIDE_SPLIT = 0.5                                            # batas sisi (generate_vqa)
GLOBAL_DIM = (len(GRADE_IDS) + 1 + len(COLOR_IDS) + 2 + 3 + 2 * len(GRADE_IDS)
              + len(GRADE_IDS) * len(COLOR_IDS))                  # 53
LOCAL_DIM  = len(GRADE_IDS) + len(COLOR_IDS) + 3 + 1 + 1    # 16
VISUAL_DIM = GLOBAL_DIM + LOCAL_DIM                         # 69

# ---------------------------------------------------------------------------
# Hyperparameter model & training
# ---------------------------------------------------------------------------
EMB_DIM     = 128        # dimensi embedding kata
LSTM_HID    = 128        # dimensi hidden LSTM (vektor pertanyaan)
LSTM_LAYERS = 1
FUSION_HID  = 256        # lebar trunk FC setelah fusion
DROPOUT     = 0.3
FUSION      = "concat_mul"  # "concat" = [q, v] ; "concat_mul" = [q, v, q*v]

BATCH_SIZE  = 64
EPOCHS      = 100      # dinaikkan dari 40 (tuning di VAL, 23 Sep 2026)
LR          = 1e-3
WEIGHT_DECAY = 1e-5
PATIENCE    = 15         # early stopping (dari 6; v1 berhenti terlalu dini, lihat README)
ML_THRESHOLD = 0.5       # ambang sigmoid utk multi_label
SEED        = 42

# ---------------------------------------------------------------------------
# Jalur & level — IDENTIK dengan vqa/eval_vqa.py (dataset 22 tipe)
#   Jalur A = grade (gold dari label manusia), Jalur B = warna (pseudo-label HSV),
#   Jalur C = komposit grade+warna.
# ---------------------------------------------------------------------------
COLOR_TYPES = {"which_colors", "count_color", "color_breakdown", "object_color",
               "count_colors"}
COMPOSITE_TYPES = {"grade_color_global", "object_color_grade"}
LOCAL_TYPES = {"object_grade", "object_color", "object_position", "object_marketable",
               "object_color_grade"}

# Tipe yang SELALU dijawab kepala ML (sigmoid). object_color bisa 1 atau >1 warna
# di gold; routing berdasarkan answer_type gold akan membocorkan "berapa warna"
# ke model, jadi object_color selalu lewat kepala ML (routing per question_type).
ML_TYPES = {"which_grades", "grades_on_side", "grade_breakdown", "which_colors",
            "color_breakdown", "grade_color_global", "object_color",
            "object_color_grade"}

SEEDS = [42, 1, 2, 3, 4]   # untuk laporan mean ± sd (run utama = SEED)


def gold_path(split, lang=LANG):
    return os.path.join(DATA_VQA, f"vqa_{split}_{lang}.json")


def track_of(qtype):
    if qtype in COMPOSITE_TYPES:
        return "C"
    return "B" if qtype in COLOR_TYPES else "A"


def level_of(qtype):
    return "local" if qtype in LOCAL_TYPES else "global"


def head_of(qtype):
    return "ml" if qtype in ML_TYPES else "oe"
