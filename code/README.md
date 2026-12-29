# Kode Reproduksi — UAS Pembelajaran Mesin

Seluruh tiga tugas UAS (deteksi fraud, peramalan penjualan ritel, dan segmentasi pelanggan) serta pembuatan `laporan.pdf` dan pemeriksaan format tiga berkas CSV dijalankan melalui **satu perintah**.

## Lingkungan, Versi Paket, dan Seed

- **Python:** `3.12.10`
- **Random Seed Global:** `42` (ditetapkan pada `task1_fraud.py`, `task2_ritel.py`, dan `task3_segmentasi.py`)
- **Perangkat Uji Utama:** Intel64 Family 6 Model 141 Stepping 1 (12 threads), ~16 GB RAM
- **Versi Paket yang Digunakan Saat Pengujian (`code/requirements.txt`):**
  - `numpy==2.5.5`, `pandas==3.1.2`, `scipy==1.18.1`, `scikit-learn==1.10.0`
  - `polars==2.2.0`, `pyarrow==27.0.0`, `duckdb==2.0.1`
  - `lightgbm==4.7.0`, `xgboost==3.5.0`
  - `matplotlib`, `joblib==1.6.0`

## Path Data Lokal (Tidak Disimpan di GitHub)

Letakkan hasil ekstraksi ketiga ZIP di satu folder induk (nama folder ritel dapat berupa `retail` atau `ritel`):

```text
<data-root>/
├── fraud/Fraud_Mahasiswa/        # train/, validation/, test/, fitur.csv, sample_submission.csv
├── retail/ (atau ritel/)         # train.csv, validation.csv, test.csv, stok.csv, sample_submission.csv
└── segmentasi/Segmentasi_Mahasiswa/
    ├── customers.parquet
    ├── products.parquet
    ├── vouchers.parquet
    ├── customer_reviews.parquet
    ├── transactions/*.parquet
    ├── browsing_history/*.parquet
    └── sample_submission.csv
```

Tautan unduhan dan SHA-256 ZIP tercatat pada `../DATA_NEEDED.md`.

## Perintah Reproduksi Tunggal

Jalankan dari direktori utama repository:

```bash
python -m pip install -r code/requirements.txt
python code/run_all.py --data-root /path/ke/data-root
```

Urutan langkah `code/run_all.py`:
1. `code/task1_fraud.py` → `prediksi_klasifikasi.csv`, `outputs/task1_*.png`, `outputs/task1_summary.json`, model di `models/`
2. `code/task2_ritel.py` → `prediksi_regresi.csv`, `outputs/task2_*.png`, `outputs/task2_summary.json`, model di `models/`
3. `code/task3_segmentasi.py` → `cluster.csv`, `outputs/task3_*.png`, `outputs/task3_summary.json`, pipeline di `models/`
4. `code/build_report.py` → `laporan.pdf` (membaca JSON dan grafik dari `outputs/`)
5. `code/validate_submissions.py` → audit ketat header, jumlah baris, keunikan & kelengkapan ID, tanpa NaN/Inf, serta rentang nilai ketiga CSV.

## Model Tersimpan & Cara Melatih Ulang

Biner model diabaikan oleh `.gitignore` (`models/*`) agar ukuran repository tetap ringan. Untuk melatih ulang model tertentu secara terpisah:

```bash
python code/task1_fraud.py --data-dir "<data-root>/fraud/Fraud_Mahasiswa" --out-dir outputs --model-dir models --sub-path prediksi_klasifikasi.csv
python code/task2_ritel.py --data-dir "<data-root>/ritel" --out-dir outputs --model-dir models --sub-path prediksi_regresi.csv
python code/task3_segmentasi.py --data-dir "<data-root>/segmentasi/Segmentasi_Mahasiswa" --out-dir outputs --model-dir models --sub-path cluster.csv
```
