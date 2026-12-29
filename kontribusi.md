# Kontribusi Anggota dan Penggunaan Alat Bantu

## Pembagian Kerja

| Anggota | NIM | Pekerjaan | Tautan Pull Request / Commit |
|---|---|---|---|
| Muammar Yaldi Fadhil | 101032300019 | Pipeline fraud, peramalan ritel, segmentasi pelanggan, eksperimen model pada data penuh, keluaran CSV, peninjauan & merge PR #1, pemulihan `code/README.md`, perbaikan path `run_all.py`, dan penyempurnaan tata letak `laporan.pdf` | Commit awal `9b0d373`, merge [PR #1](https://github.com/Lianaulya/uas-ml/pull/1) (`3ff9711`) |
| Ghavind Azzarya | 101032300012 | Perapian struktur repository kelompok, `README.md`, `DATA_NEEDED.md` (inventaris & SHA-256 ZIP), format laporan akademik Telkom University (`code/build_report.py`), dukungan path `retail`/`ritel`, penyesuaian validator CSV, dan peninjauan ketiga tugas | [PR #1](https://github.com/Lianaulya/uas-ml/pull/1) (commit `a7b085b`, **merged**) |

Kedua anggota telah meninjau pembagian waktu, pemilihan dan keterbatasan metrik, isi `laporan.pdf`, format ketiga berkas CSV, serta kemampuan menjalankan ulang seluruh pipeline.

## Penggunaan Alat Bantu AI

| Alat | Kegunaan | Pemeriksaan Anggota |
|---|---|---|
| Antigravity (Gemini) | Membantu menyusun pipeline hemat memori (DuckDB/Polars + GBDT), skrip model, visualisasi, peninjauan & merge PR #1, pemulihan `code/README.md`, serta perbaikan layout `laporan.pdf` | Kode dieksekusi pada data penuh, hasil dibandingkan dengan metrik validation, `laporan.pdf` diperiksa visual per halaman, dan tiga CSV divalidasi terhadap `sample_submission.csv` |
| OpenAI Codex | Membantu membaca instruksi, menggabungkan struktur repository, menyesuaikan pencarian folder data, menyusun pemeriksaan CSV, dan merapikan format laporan kelompok | Perubahan diperiksa di repository lokal, pipeline divalidasi secara sintaksis (`py_compile`), CSV diuji pada data asli, dan isi laporan dibandingkan dengan ringkasan JSON |

Seluruh angka dalam laporan berasal langsung dari berkas ringkasan eksperimen (`outputs/task*_summary.json`) yang dihasilkan oleh skrip.
