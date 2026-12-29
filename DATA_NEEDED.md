# Data UAS yang diperlukan

Dataset UAS sudah tersedia secara lokal di luar repository dan sudah diperiksa.

Lokasi hasil ekstraksi yang dipakai saat pengembangan adalah `E:\UAS-ML-Datasets\extracted`. Berikan lokasi itu melalui opsi `--data-root` saat menjalankan pipeline.

Inventaris yang terdeteksi adalah 24 berkas fraud, 7 berkas ritel, dan 50 berkas segmentasi. Ketiga ZIP lolos `ZipFile.testzip()` dan tidak diubah.

SHA-256 ZIP yang diverifikasi:

- Fraud_Mahasiswa.zip `7cc5e4b1415a6e47d60b5403ba1640f7c6b2625355a56ad85095e57f246b6f1e`
- Ritel_Mahasiswa.zip `a7dcd07991bea114bf05ad51200604d94dc6055e22be37310953d617a2020569`
- Segmentasi_Mahasiswa.zip `b2c996a248645e5e11977494924bb202258976c996275396f88148a791561d1d`

Letakkan hasil ekstraksi pada folder induk berikut:

- `<data-root>/fraud/`
- `<data-root>/retail/`
- `<data-root>/segmentasi/`

Tautan dari PDF UAS:

- [Fraud](https://drive.google.com/file/d/1Wm6luiWBHM9aEOSCxeg2aGEBuUL_hINW/view?usp=drivesdk)
- [Ritel](https://drive.google.com/file/d/1GlLn0NclpMJvmJ_t3XrZwvunCk1_hqL8/view?usp=drivesdk)
- [Segmentasi](https://drive.google.com/file/d/19AqmAlNBFToWBk9nCKxI05QriK2o0EcC/view?usp=drivesdk)
- [Folder Google Drive](https://drive.google.com/drive/folders/1iy1oe_iGcjw2rQ1GBoK1_aaYVmHoM3J4)

Sebelum hasil dikumpulkan, `code/validate_submissions.py` memeriksa header, jumlah baris, urutan ID, nilai kosong, rentang probabilitas, unit negatif, serta label cluster.
