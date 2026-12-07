# VQA CNN+LSTM — Baseline Pembanding 2 (learned answerer, "mata" CNN)

Baseline VQA standar (gaya Antol dkk., 2015) untuk dibandingkan dengan penjawab **template**
MangoVQA dan baseline **YOLO+LSTM** (`../vqa_lstm_baseline`). Hanya "mata" yang berbeda:
ResNet pralatih ImageNet membaca gambar penuh + potongan mangga (kotak gold, soal lokal)
+ 4 angka posisi kotak. Enkoder pertanyaan, fusi `[q, v, q*v]`, kepala, kosakata, split,
dan metrik **identik** dengan Baseline 1 (diimpor dari `../vqa_lstm_baseline`, tidak diubah).

## Berkas
| Berkas | Isi |
|---|---|
| `cnn_cfg.py` | varian CNN (`resnet50_frozen`, `resnet18_ft`, `vgg16_frozen`), ukuran citra, normalisasi |
| `extract_cnn_features.py` | ekstraksi fitur CNN beku -> `cache/<varian>/feat_{split}.npz` |
| `cnn_data_model.py` | dataset & model CNN+LSTM |
| `cnn_train.py` | pelatihan (val untuk pilih epoch & early stopping, patience 15) |
| `cnn_evaluate.py` | evaluasi di test + McNemar terhadap template & YOLO+LSTM |
| `cnn_analysis.py` | angka laporan, gambar per tipe/jalur, kurva latih, confusion matrix, `runs/` ala YOLO |
| `docs/` | skrip & gambar arsitektur, contoh potongan, perbandingan tiga sistem |

## Cara jalan (urut)
Jalankan dulu `../vqa_lstm_baseline/build_vocab.py` (kosakata dipakai bersama).
```bash
python extract_cnn_features.py --variant resnet50_frozen
python cnn_train.py --variant resnet50_frozen --seed 42      # ulangi utk --seed 1 2 3 4
python cnn_evaluate.py --variant resnet50_frozen
python cnn_analysis.py --variant resnet50_frozen
```
Folder `cache/` dan `runs/` (fitur, bobot `*.pt`, hasil) tidak disertakan di repo;
semuanya dapat dibangkitkan ulang dengan langkah di atas.
