# UAS Pembelajaran Mesin

Repository kelompok ini berisi tiga tugas UAS pada data fraud, penjualan ritel, dan pelanggan. Data asli disimpan di komputer lokal. Dataset dan arsip ZIP tidak disertakan di GitHub.

## Berkas pengumpulan

- `laporan.pdf`
- `prediksi_klasifikasi.csv`
- `prediksi_regresi.csv`
- `cluster.csv`
- `code/`
- `kontribusi.md`

## Struktur data lokal

Letakkan hasil ekstraksi dataset pada satu folder induk. Nama folder ritel dapat berupa `retail` atau `ritel`.

```text
uas_ml_data/
├── fraud/Fraud_Mahasiswa/
│   ├── train/*.parquet
│   ├── validation/*.parquet
│   ├── test/*.parquet
│   ├── fitur.csv
│   └── sample_submission.csv
├── retail/
│   ├── train.csv
│   ├── validation.csv
│   ├── test.csv
│   ├── stok.csv
│   └── sample_submission.csv
└── segmentasi/Segmentasi_Mahasiswa/
    ├── customers.parquet
    ├── transactions/*.parquet
    ├── browsing_history/*.parquet
    ├── customer_reviews.parquet
    └── sample_submission.csv
```

## Menjalankan ulang

Pasang dependensi pada `code/requirements.txt`, lalu jalankan dari direktori utama repository.

```powershell
python -m pip install -r code/requirements.txt
python code/run_all.py --data-root "E:\UAS-ML-Datasets\extracted"
```

Pipeline menjalankan tiga tugas, menulis ringkasan eksperimen serta model ke folder lokal yang diabaikan Git, membuat `laporan.pdf`, lalu menjalankan pemeriksaan tiga CSV.

Untuk memeriksa CSV tanpa melatih ulang, jalankan perintah berikut setelah data tersedia.

```powershell
python code/validate_submissions.py `
  --repo-dir . `
  --data-root "E:\UAS-ML-Datasets\extracted"
```

## Isi analisis

### Tugas 1, deteksi fraud

Pipeline memakai pembagian hari untuk train, validation, dan test. Model membandingkan SGD Logistic, LightGBM, XGBoost, serta blend LightGBM dan XGBoost. Penilaian operasional memakai antrean 250 transaksi dengan probabilitas tertinggi setiap hari. Laporan menyertakan precision, recall, PR-AUC, ROC-AUC, false alarm, dan kasus fraud yang terlewat.

### Tugas 2, peramalan penjualan

Pipeline membandingkan baseline rata-rata empat minggu, LightGBM Tweedie, XGBoost Tweedie, LightGBM Poisson, dan blend. Evaluasi memakai WAPE, MAE, RMSE, bias, horizon pekan, analisis slow sellers, serta uji penghapusan fitur promo dan harga.

### Tugas 3, segmentasi pelanggan

Pipeline menggabungkan fitur transaksi, browsing, dan ulasan setelah audit rekonsiliasi. Beberapa representasi fitur, jumlah cluster, serta metode dibandingkan. Laporan mencatat silhouette, validasi temporal, kestabilan tiga seed, profil segmen, dan usulan aksi.

## Catatan sumber dan pemeriksaan

Kode pada repository ini disusun berdasarkan instruksi, struktur data, dan format keluaran pada dokumen UAS. Riwayat commit berasal dari pengerjaan tugas UAS dan pemeriksaan kelompok. Perubahan mencakup pencarian folder `retail` dan `ritel`, orkestrator lokal, pemeriksaan CSV yang mempertahankan urutan ID sample, laporan kelompok, README utama, dan dokumentasi kontribusi.

Hasil CSV yang ada di root telah diperiksa terhadap `sample_submission.csv` lokal. Identitas kedua anggota sudah dicantumkan pada `laporan.pdf` dan `kontribusi.md`.
