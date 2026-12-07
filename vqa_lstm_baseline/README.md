# VQA YOLO+LSTM — Baseline Pembanding (learned answerer)

Baseline *learned* untuk dibandingkan dengan lapisan penjawab **template rule-based**
MangoVQA (Paper 3). Terisolasi: folder ini tidak mengubah apa pun di `vqa/`; hanya
meng-`import` `vqa/color.py` & `vqa/eval_vqa.py` dan meniru setelan YOLO-nya, sehingga
"mata" (deteksi + warna), gold, split, dan metrik **identik** — yang beda murni penjawabnya.

Versi aktif: **23 Sep 2026, dataset 22 tipe** (test 2.554 soal, Jalur A/B/C).

## Arsitektur
```
pertanyaan --emb(128)--> LSTM(128) = q ----\
                                            [q, v, q*v] --> 2x FC 256 --> kepala tunggal (softmax, 28)
fitur visual (69) --Linear+ReLU--> v(128) -/                         \-> kepala jamak  (sigmoid, 83)
```
- Fitur visual 69 = GLOBAL 53 (grade 4, total 1, warna 7, luas 2, posisi 3, grade per sisi 8,
  grade×warna 28) + LOKAL 16 (grade, warna, posisi, xc, luas objek yang ditanya).
- Label jamak = string utuh ("Class 1:3", "Extra Class:Kuning") → dinilai dengan gold yang sama
  persis dengan template. Kepala dipilih per `question_type` (`cfg.head_of`); `object_color` selalu
  lewat kepala jamak agar jumlah warna tidak bocor dari gold.
- Setelan dipilih di **val** (test tak disentuh): concat+perkalian, maks 100 epoch, patience 15.
  Run awal (concat, patience 6) berhenti terlalu dini → `grades_on_side` 0,62; diarsipkan di
  `cache_v1_concat_p6/`.

## Cara jalan (urut)
```bash
python build_vocab.py            # 55 kata, 28 jawaban tunggal, 83 label jamak
python extract_features.py       # YOLO train16 -> cache/feat_{split}_id.npz (test: 5 lokal missed = template)
python train.py --seed 42        # ulangi utk --seed 1 2 3 4  (~6-8 menit/seed, CPU)
python evaluate.py               # metrik test semua seed + mean±sd
python report_data.py            # tabel perbandingan + gambar Jalur A
python significance.py           # jawaban template per soal (terverifikasi identik) + McNemar + bootstrap
python build_report.py           # -> Documents\A Disertation Deliverables\Hasil_Evaluasi_Baseline_YOLO_LSTM_test.docx
```

## Hasil (test, id) — lihat `cache/comparison_test_id.md`
| | Template | YOLO+LSTM (5 seed) |
|---|---:|---:|
| Jalur A global tunggal (acc) | 0,919 | 0,912 ± 0,002 |
| Jalur A lokal tunggal (acc) | 0,937 | 0,944 ± 0,002 |
| Jalur A global jamak (F1) | 0,846 | 0,834 ± 0,005 |
| Makro 22 tipe | 0,919 | 0,905 ± 0,001 |

- Jalur A: selisih makro +0,008, IK 95% bootstrap per citra [−0,001; 0,021] → tidak signifikan.
- Semua 22 tipe: +0,016, IK 95% [0,004; 0,031]; McNemar 47 vs 8 soal, p < 0,0001 → template unggul.
- Keunggulan template ada di penghitungan tepat, rincian "Label:N", warna per objek, dan tipe komposit.

## Catatan data
- Split = nama folder `data/4-class/images/{train,val,test}` (327/70/71); `data.yaml` tidak dipakai.
- 1 citra byte-identik train↔val (`reject_5` = `reject_10`); tidak ada duplikat yang menyentuh test.
- Val dipakai untuk memilih setelan & early stopping → laporkan baseline di test saja.
- Hasil lama 18 tipe (8 Jul 2026) diarsipkan di `cache_old_18tipe_2026-07-08/`.

## Hasil pelatihan, gambar, laporan & aplikasi (23 Sep 2026)
```bash
python example_data.py           # contoh nyata + pola kesalahan kiri/kanan
python make_runs.py              # runs/lstm_baseline_seed42/ ala YOLO: args.yaml, results.csv/png,
                                 #   weights/best.pt, confusion_matrix(_normalized), P/R/F1/PR_curve, labels.jpg, val_batch0_pred.jpg
python make_figures.py           # gambar ilmiah: metodologi, arsitektur, flowchart uji, output, kurva, confusion
python build_report.py --lengkap # -> Documents\A Disertation Deliverables\Laporan_Lengkap_Baseline_YOLO_LSTM_vs_MangoVQA.docx
streamlit run vqa_lstm_baseline/app_compare.py   # (dari C:\Users\Lenovo\Mango-YOLO) aplikasi pembanding Template vs LSTM
```
- Kurva val loss: seed 42 dilatih ulang dengan `train.py --out-dir cache/rerun_valloss` → bobot IDENTIK dengan `cache/model.pt`.
- Val loss minimum di epoch 2 lalu naik walau akurasi/F1 val membaik → model overconfident (dilaporkan sebagai keterbatasan).
