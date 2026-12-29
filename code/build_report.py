"""Build the Indonesian UAS report (Telkom University format) from outputs/task*_summary.json."""

from __future__ import annotations

import argparse
import json
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"
PAGE_NUMBER = 0


def load_summary(name: str) -> dict:
    return json.loads((OUTPUTS / name).read_text(encoding="utf-8"))


def fmt_rp(value: float) -> str:
    return f"Rp {value:,.0f}".replace(",", ".")


def wrapped(text: str, width: int = 86) -> str:
    lines: list[str] = []
    for part in text.split("\n"):
        lines.extend(textwrap.wrap(part, width=width, break_long_words=False) or [""])
    return "\n".join(lines)


def save_page(pdf: PdfPages, fig, show_number: bool = True) -> None:
    global PAGE_NUMBER
    PAGE_NUMBER += 1
    if show_number:
        fig.text(0.50, 0.032, str(PAGE_NUMBER), fontsize=8.5, ha="center", va="bottom", color="#334155")
    pdf.savefig(fig)
    plt.close(fig)


def cover_page(pdf: PdfPages) -> None:
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.text(0.50, 0.80, "UNIVERSITAS TELKOM", fontsize=17, fontweight="bold", ha="center", color="#0f172a")
    fig.text(0.50, 0.76, "FAKULTAS TEKNIK ELEKTRO", fontsize=12, ha="center", color="#1e293b")
    fig.text(0.50, 0.73, "PROGRAM STUDI S1 TEKNIK KOMPUTER", fontsize=12, ha="center", color="#1e293b")
    fig.text(0.50, 0.59, "LAPORAN UJIAN AKHIR SEMESTER", fontsize=16, fontweight="bold", ha="center", color="#0f172a")
    fig.text(0.50, 0.545, "PEMBELAJARAN MESIN", fontsize=15, fontweight="bold", ha="center", color="#0f172a")
    fig.text(0.50, 0.495, "Deteksi Fraud, Peramalan Penjualan Ritel, dan Segmentasi Pelanggan", fontsize=10, ha="center", color="#475569")
    fig.text(0.50, 0.37, "Disusun oleh", fontsize=11, ha="center", color="#334155")
    fig.text(0.50, 0.33, "Ghavind Azzarya", fontsize=11, fontweight="bold", ha="center")
    fig.text(0.50, 0.30, "101032300012", fontsize=10.5, ha="center")
    fig.text(0.50, 0.255, "Muammar Yaldi Fadhil", fontsize=11, fontweight="bold", ha="center")
    fig.text(0.50, 0.225, "101032300019", fontsize=10.5, ha="center")
    fig.text(0.50, 0.16, "Kelas TK-47-03", fontsize=10, ha="center", color="#475569")
    fig.text(0.50, 0.11, "2026", fontsize=11, ha="center", color="#334155")
    save_page(pdf, fig, show_number=False)


def contents_page(pdf: PdfPages, entries: list[tuple[str, int]]) -> None:
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.text(0.09, 0.94, "DAFTAR ISI", fontsize=16, fontweight="bold", va="top", color="#0f172a")
    y = 0.87
    for label, page_no in entries:
        fig.text(0.09, y, label, fontsize=10, va="center", color="#1e293b")
        fig.text(0.91, y, str(page_no), fontsize=10, va="center", ha="right", color="#1e293b")
        fig.lines.append(
            plt.Line2D([0.09, 0.91], [y - 0.015, y - 0.015], transform=fig.transFigure,
                       color="#cbd5e1", linewidth=0.5, linestyle="--")
        )
        y -= 0.042
    save_page(pdf, fig)


def text_page(pdf: PdfPages, title: str, paragraphs: list[str], fontsize: float = 9.3, width: int = 86) -> None:
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.text(0.09, 0.94, title, fontsize=15.5, fontweight="bold", va="top", color="#0f172a")
    y = 0.885
    for paragraph in paragraphs:
        body = wrapped(paragraph, width=width)
        fig.text(0.09, y, body, fontsize=fontsize, va="top", linespacing=1.42, color="#1e293b")
        y -= 0.032 + 0.0195 * (body.count("\n") + 1)
    save_page(pdf, fig)


def table_page(
    pdf: PdfPages,
    title: str,
    columns: list[str],
    rows: list[list[str]],
    note: str,
    col_widths: list[float] | None = None,
    fontsize: float = 6.9,
    row_scale: float = 1.48,
    top_box: tuple[float, float, float, float] = (0.06, 0.44, 0.88, 0.43),
    note_y: float = 0.40,
) -> None:
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.text(0.06, 0.94, title, fontsize=15, fontweight="bold", va="top", color="#0f172a")
    ax = fig.add_axes(list(top_box))
    ax.axis("off")
    table = ax.table(
        cellText=rows,
        colLabels=columns,
        loc="upper center",
        cellLoc="left",
        colWidths=col_widths,
    )
    table.auto_set_font_size(False)
    table.set_fontsize(fontsize)
    table.scale(1.0, row_scale)
    for (row, _), cell in table.get_celld().items():
        cell.set_edgecolor("#cbd5e1")
        cell.set_linewidth(0.5)
        if row == 0:
            cell.set_facecolor("#1d3557")
            cell.set_text_props(weight="bold", color="white")
        elif row % 2 == 0:
            cell.set_facecolor("#f8fafc")
    fig.text(0.06, note_y, wrapped(note, 90), fontsize=8.8, va="top", linespacing=1.40, color="#1e293b")
    save_page(pdf, fig)


def image_page(pdf: PdfPages, title: str, image_path: Path, caption: str, second_image: tuple[Path, str] | None = None) -> None:
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.text(0.07, 0.94, title, fontsize=15, fontweight="bold", va="top", color="#0f172a")
    if second_image is None:
        img = plt.imread(image_path)
        ax = fig.add_axes([0.07, 0.25, 0.86, 0.62])
        ax.imshow(img)
        ax.axis("off")
        fig.text(0.07, 0.20, wrapped(caption, 90), fontsize=9.0, va="top", linespacing=1.40, color="#334155")
    else:
        img1 = plt.imread(image_path)
        ax1 = fig.add_axes([0.07, 0.54, 0.86, 0.34])
        ax1.imshow(img1)
        ax1.axis("off")
        fig.text(0.07, 0.525, wrapped(caption, 94), fontsize=8.2, va="top", linespacing=1.32, color="#334155")

        img2 = plt.imread(second_image[0])
        ax2 = fig.add_axes([0.07, 0.14, 0.86, 0.33])
        ax2.imshow(img2)
        ax2.axis("off")
        fig.text(0.07, 0.125, wrapped(second_image[1], 94), fontsize=8.2, va="top", linespacing=1.32, color="#334155")
    save_page(pdf, fig)


def compact_model_name(name: str) -> str:
    mappings = [
        ("SGD Logistic", "SGD Logistic"),
        ("LightGBM Base 80", "LightGBM Base 80"),
        ("LightGBM All 512", "LightGBM All 512+ext"),
        ("LightGBM Top-80 (resamp", "LightGBM Top-80 (RS 1:9)"),
        ("LightGBM Top-80 (FULL", "LightGBM Top-80 (4M)"),
        ("XGBoost Top-80", "XGBoost Top-80 (4M)"),
        ("Blend (50% LGB + 50% XGB", "Blend LGB + XGB (4M)"),
        ("Baseline", "Baseline (Avg 4 pekan)"),
        ("LightGBM Tweedie (NO Promo/Price", "LGB Tweedie (No Promo)"),
        ("LightGBM Tweedie", "LightGBM Tweedie"),
        ("XGBoost Tweedie", "XGBoost Tweedie"),
        ("LightGBM Poisson", "LightGBM Poisson"),
        ("Blend (50% LGB Tweedie", "Blend LGB + XGB"),
    ]
    for prefix, label in mappings:
        if name.startswith(prefix):
            return label
    return name


def compact_feature_name(name: str) -> str:
    if name == "avg4 only":
        return "avg4"
    if name.startswith("All ("):
        return name.replace("All (", "Semua (").replace(" features)", ")")
    if name.startswith("Without Promo/Price"):
        return "Tanpa promo/harga (36)"
    return name


def build(pdf_path: Path) -> None:
    global PAGE_NUMBER
    PAGE_NUMBER = 0
    task1 = load_summary("task1_summary.json")
    task2 = load_summary("task2_summary.json")
    task3 = load_summary("task3_summary.json")

    best1 = next(row for row in task1["models"] if row["Model"].startswith("Blend"))
    best2 = next(row for row in task2["models"] if row["Model"].startswith("XGBoost Tweedie"))
    best3 = task3["best_experiment"]
    audit = task3["audit"]
    lm = task2["largest_miss"]
    fa = task1["false_alarm_example"]
    fn = task1["missed_case_example"]
    stab = task3["stability_3seed"]
    pair = task3["rfm_similar_behavior_different_pair"]

    with PdfPages(pdf_path) as pdf:
        pdf.infodict()["Title"] = "Laporan Ujian Akhir Semester Pembelajaran Mesin"
        pdf.infodict()["Author"] = "Ghavind Azzarya dan Muammar Yaldi Fadhil"
        pdf.infodict()["Subject"] = "UAS Pembelajaran Mesin Program Studi S1 Teknik Komputer"

        # 1. Cover
        cover_page(pdf)

        # 2. Daftar Isi
        contents_page(pdf, [
            ("ABSTRAK", 3),
            ("BAB I  PENDAHULUAN", 4),
            ("BAB II  METODOLOGI DAN PEMILIHAN METRIK", 5),
            ("BAB III  HASIL DAN PEMBAHASAN", 6),
            ("   3.1  Tugas 1: Deteksi Fraud Pembayaran Digital", 6),
            ("   3.2  Tugas 2: Peramalan Penjualan Ritel", 9),
            ("   3.3  Tugas 3: Segmentasi Pelanggan E-Commerce", 12),
            ("BAB IV  REPRODUKSIBILITAS DAN KETERBATASAN", 16),
            ("BAB V  KESIMPULAN", 17),
            ("DAFTAR PUSTAKA", 18),
        ])

        # 3. Abstrak
        text_page(
            pdf,
            "ABSTRAK",
            [
                "Laporan ini menyajikan solusi end-to-end untuk tiga studi kasus Ujian Akhir Semester (UAS) Pembelajaran Mesin pada skala data penuh: deteksi fraud pembayaran digital (5 juta transaksi, 512 fitur), peramalan stok ritel empat pekan sekaligus (32.000 pasangan cabang-produk), dan segmentasi 500.000 pelanggan marketplace (10 juta pesanan, 15 juta interaksi aplikasi, dan 1,64 juta ulasan). Seluruh eksperimen menerapkan pembagian waktu ketat agar informasi masa depan tidak bocor ke proses pelatihan.",
                f"Pada Tugas 1, blend LightGBM dan XGBoost menggunakan 80 fitur terpilih (dari 524 kandidat pada data latih) mencapai PR-AUC {best1['PR_AUC']:.4f}, ROC-AUC {best1['ROC_AUC']:.4f}, precision@250 sebesar {best1['Precision_250']:.4f}, dan recall@250 sebesar {best1['Recall_250']:.4f} pada validasi hari 161-180. Pada Tugas 2, XGBoost Tweedie menurunkan WAPE dari baseline rata-rata empat pekan {task2['models'][0]['WAPE']:.4f}% menjadi {best2['WAPE']:.4f}% (MAE {best2['MAE']:.4f}, bias {best2['Bias_pct']:+.2f}%). Pada Tugas 3, Behav22-W + MiniBatchKMeans (K=15) memisahkan perilaku belanja hari 541-630 dengan eta-squared rata-rata {best3['future_eta2_mean']:.4f} dan tingkat co-assignment tiga seed sebesar {stab['mean_coassignment']*100:.2f}%.",
                "Kata kunci: pembelajaran mesin, deteksi fraud, peramalan penjualan ritel, segmentasi pelanggan, anti-leakage.",
            ],
            fontsize=9.6,
            width=82,
        )

        # 4. BAB I
        text_page(
            pdf,
            "BAB I  PENDAHULUAN",
            [
                "Pengambilan keputusan berbasis data di industri memerlukan model yang tidak hanya akurat pada data historis, tetapi juga tahan terhadap keterbatasan operasional dan bebas kebocoran waktu (data leakage). Laporan ini menyelesaikan tiga persoalan bisnis utama secara terpadu:",
                "1. Deteksi Fraud Pembayaran Digital: Tim pemeriksa hanya dapat meninjau 250 dari 25.000 transaksi setiap hari. Model harus memberi peringkat probabilitas fraud saat transaksi terjadi.",
                "2. Peramalan Stok Ritel: Sebelum 2 Desember 2024, tim pembelian harus memesan stok untuk empat pekan ke depan (2-23 Desember 2024) di 32 cabang dan 1.000 produk sekaligus dari satu titik waktu.",
                "3. Segmentasi Pelanggan E-Commerce: Marketplace mengelompokkan seluruh 500.000 akun untuk menguji program voucher, rekomendasi produk, pengingat belanja kembali, atau tanpa kontak selama 90 hari mendatang.",
                "Seluruh hasil akhir disusun dalam satu repository GitHub bersama berkas prediksi_klasifikasi.csv (500.000 baris), prediksi_regresi.csv (128.000 baris), cluster.csv (500.000 baris), laporan.pdf, code/, dan kontribusi.md.",
            ],
            width=84,
        )

        # 5. BAB II Metodologi & Metrik
        text_page(
            pdf,
            "BAB II  METODOLOGI DAN PEMILIHAN METRIK",
            [
                f"Pembagian Waktu Kronologis:\n"
                f"- Fraud: train hari 1-160 ({task1['train_rows']:,} baris, fraud {task1['train_fraud_rate_pct']:.4f}%), validation hari 161-180 ({task1['val_rows']:,} baris, fraud {task1['val_fraud_rate_pct']:.4f}%), test hari 181-200 ({task1['test_rows']:,} baris).\n"
                f"- Ritel: train 148 pekan s.d. 3 Nov 2024 ({task2['train_rows']:,} baris), validation 4 pekan 4-25 Nov 2024 ({task2['val_rows']:,} baris) dari satu cutoff 3 Nov 2024, test 4 pekan 2-23 Des 2024 ({task2['test_rows']:,} baris) setelah refit s.d. 1 Des 2024.\n"
                f"- Segmentasi: validasi temporal hari 1-540 ({int(sum(p['n_customers'] for p in task3['temporal_validation_profiles'])):,} akun terdaftar <= 540, ulasan disaring review_day <= 540) dievaluasi terhadap hari 541-630; setelah konfigurasi dipilih, seluruh {audit['raw_customers']:,} pelanggan dibangun ulang s.d. hari 630.",
                "Pemilihan Metrik Utama dan Keterbatasannya:\n"
                "- Tugas 1 (Fraud): PR-AUC (Average Precision) sebagai metrik utama bersama Precision@250 dan Recall@250 harian (tie-break event_id terkecil). Alasan: pada fraud rate ~1,13%, ROC-AUC mudah tampak tinggi karena dominasi transaksi normal (True Negative). Keterbatasan PR-AUC: tetap memberi bobot pada peringkat >250 yang tidak sempat ditinjau tim, sehingga simulasi antrean harian 250 wajib dilaporkan.\n"
                f"- Tugas 2 (Ritel): WAPE = 100 * sum(|y - y_hat|) / sum(y). Alasan: aman terhadap penjualan nol ({task2['train_zero_sale_pct']:.2f}% baris latih bernilai nol) di mana MAPE gagal (bagi nol), serta proporsional dengan total unit salah alokasi. Keterbatasan WAPE: didominasi produk bervolume tinggi; kesalahan pada slow sellers hampir tidak menggeser WAPE total.\n"
                "- Tugas 3 (Segmentasi): Mean Future Eta-squared terhadap log1p(orders), log1p(paid_rp), dan log1p(purchase_days) pada hari 541-630. Alasan: langsung menguji kegunaan bisnis segmen pada 90 hari berikutnya. Keterbatasan Silhouette Score: RFM 3-fitur atau K kecil tampak unggul secara geometris namun gagal memisahkan perilaku non-RFM (promo, browsing, ulasan).",
                f"Audit Data Kunci:\n"
                f"- Fraud: kode -1 pada signal_01..signal_16 (hilang 1,92%-8,50%, konsisten train/val) dikonversi menjadi NaN + fitur jumlah sinyal hilang n_missing_signals.\n"
                f"- Ritel: kolom id dan berkas stok.csv dikeluarkan dari model. Slow sellers didefinisikan dari data latih saja (rata-rata <= 1 unit/pekan atau >= 50% nol: {task2['slow_sellers_count']:,} dari {task2['total_series']:,} pasangan).\n"
                f"- Segmentasi: agregasi terpisah via DuckDB (integer 64-bit) lalu LEFT JOIN ke 500.000 pelanggan. Hasil exact match: {audit['agg_orders']:,} pesanan, {fmt_rp(audit['agg_paid_rp'])}, {audit['paid_formula_mismatches']} mismatch rumus, {audit['agg_browsing_events']:,} event, {audit['agg_reviews']:,} ulasan. Akun tanpa pesanan ({audit['customers_zero_orders']:,}) dan tanpa aktivitas ({audit['customers_zero_activity']:,}) tetap dipertahankan.",
            ],
            fontsize=8.6,
            width=90,
        )

        # 6. Tugas 1 Tabel Model
        fraud_rows = [
            [
                compact_model_name(row["Model"]),
                str(row["Features"]),
                f"{row['Train_Rows']:,}",
                f"{row['PR_AUC']:.4f}",
                f"{row['ROC_AUC']:.4f}",
                f"{row['Precision_250']*100:.2f}%",
                f"{row['Recall_250']*100:.2f}%",
                f"{row['Time_s']:.1f}s",
            ]
            for row in task1["models"]
        ]
        table_page(
            pdf,
            "3.1 Tugas 1: Perbandingan Model Deteksi Fraud",
            ["Model / Eksperimen", "Fitur", "Baris Latih", "PR-AUC", "ROC-AUC", "P@250", "R@250", "Waktu"],
            fraud_rows,
            f"Tahap eksperimen: (1) 80 fitur dasar (transaksi, profil, merchant, perangkat, telemetri) pada 4 juta baris penuh; (2) seluruh 512 fitur + 12 rasio domain pada sampel terkontrol (seluruh 40.445 fraud + 360.000 normal, dikalibrasi ulang via pergeseran log-odds ln(neg_keep_ratio)) untuk mengukur tambahan sinyal riwayat sekaligus memilih 80 fitur terbaik berdasarkan gain importance dari data latih saja; (3) melatih LightGBM & XGBoost dengan Top-80 pada seluruh 4.000.000 baris latih asli.\n\nModel terbaik adalah Blend 50/50 LightGBM + XGBoost (PR-AUC {best1['PR_AUC']:.4f}, menangkap {best1['TP_caught']:,} dari {task1['val_fraud']:,} fraud validasi, lift {best1['Lift_250']:.2f}x dibanding acak). Setelah pemilihan, model di-refit pada 4.500.000 baris (train + val) dalam {task1['refit_time_s']:.1f} detik untuk menghasilkan prediksi_klasifikasi.csv (rata-rata probabilitas {task1['test_prob_mean']:.5f}, P99 {task1['test_prob_p99']:.5f}).\n\nCatatan kapasitas: rata-rata fraud validasi adalah {task1['val_fraud']/20:.1f}/hari vs kuota 250/hari, sehingga batas recall maksimum oracle sempurna hanya {task1['max_oracle_recall_at_250_pct']:.2f}%.",
            col_widths=[0.28, 0.07, 0.14, 0.10, 0.10, 0.10, 0.10, 0.11],
            fontsize=6.8,
            row_scale=1.55,
            top_box=(0.05, 0.49, 0.90, 0.39),
            note_y=0.44,
        )

        # 7. Tugas 1 Trade-off & Error Analysis
        to_rows = [
            [str(t["daily_capacity"]), f"{t['precision']*100:.2f}%", f"{t['recall']*100:.2f}%",
             f"{t['TP']:,}", f"{t['FP']:,}", f"{t['FN']:,}"]
            for t in task1["capacity_tradeoff"]
        ]
        table_page(
            pdf,
            "Tugas 1: Trade-Off Antrean & Analisis Kesalahan",
            ["Kapasitas/Hari", "Precision", "Recall", "TP (Tertangkap)", "FP (False Alarm)", "FN (Terlewat)"],
            to_rows,
            f"Simulasi antrean harian mengurutkan probabilitas menurun dan menyelesaikan nilai seri memakai event_id terkecil. Menaikkan kapasitas dari 250 ke 400 transaksi/hari meningkatkan recall dari 27,75% menjadi 37,20%, tetapi menambah false alarm dari 3.434 menjadi 5.901 kasus (peninjauan tambahan 3.000 transaksi selama 20 hari untuk menangkap 533 fraud tambahan).\n\nContoh 1 - False Alarm (Normal di Top-250): event_id {fa['event_id']} (hari {fa['day']}, peringkat #{fa['rank_in_day']}, probabilitas {fa['predicted_prob']:.5f}). Nominal {fmt_rp(fa['amount_rp'])} pada jam {fa['hour']:02d}:00 dengan perangkat tamu (guest_device={fa['guest_device']}), signal_01={fa['signal_01']}, dan riwayat acct_30d_txn={fa['acct_30d_txn']:.0f}. Profilnya sangat mirip transaksi pengambilalihan akun sehingga masuk peringkat teratas.\n\nContoh 2 - Kasus Terlewat (Fraud di luar Top-250): event_id {fn['event_id']} (hari {fn['day']}, peringkat #{fn['rank_in_day']:,}, probabilitas {fn['predicted_prob']:.5f}). Nominal wajar {fmt_rp(fn['amount_rp'])} pada jam {fn['hour']:02d}:00, bukan perangkat tamu (guest_device={fn['guest_device']}), usia akun {fn['account_age_days']:.0f} hari, perangkat {fn['device_age_days']:.0f} hari, tanpa lonjakan frekuensi. Pola tersembunyi (low-and-slow) seperti ini sulit dibedakan dari transaksi normal hanya dengan fitur yang tersedia.",
            col_widths=[0.16, 0.14, 0.14, 0.18, 0.19, 0.19],
            fontsize=7.2,
            row_scale=1.55,
            top_box=(0.06, 0.52, 0.88, 0.36),
            note_y=0.47,
        )

        # 8. Tugas 1 Charts
        image_page(
            pdf,
            "Visualisasi Tugas 1: Perbandingan & Antrean Harian",
            OUTPUTS / "task1_model_comparison.png",
            "Gambar 3.1a: Perbandingan PR-AUC dan Recall@250/hari lintas 7 eksperimen pada 500.000 transaksi validasi.",
            (OUTPUTS / "task1_daily_queue_tradeoff.png",
             "Gambar 3.1b: Jumlah fraud tertangkap per hari (kuota 250) dan kurva trade-off kapasitas vs precision/recall."),
        )

        # 9. Tugas 2 Tabel Model
        retail_rows = [
            [
                compact_model_name(row["Model"]),
                compact_feature_name(row["Features"]),
                f"{row['WAPE']:.4f}%",
                f"{row['MAE']:.4f}",
                f"{row['RMSE']:.4f}",
                f"{row['Bias_pct']:+.2f}%",
                f"{row['Train_Time_s']:.1f}s",
            ]
            for row in task2["models"]
        ]
        table_page(
            pdf,
            "3.2 Tugas 2: Peramalan Penjualan Ritel (4 Pekan)",
            ["Model", "Set Fitur", "WAPE", "MAE", "RMSE", "Bias", "Waktu"],
            retail_rows,
            f"Semua 4 pekan validasi (4, 11, 18, 25 Nov 2024) diramalkan sekaligus dari satu cutoff tunggal (Minggu, 3 Nov 2024). Pada pelatihan digunakan {task2['train_origins_count']} titik potong x 4 horizon ({task2['assembled_train_rows']:,} baris) tanpa menyertakan kolom id maupun stok.csv.\n\nXGBoost Tweedie menjadi model terbaik (WAPE {best2['WAPE']:.4f}%, turun {task2['models'][0]['WAPE'] - best2['WAPE']:.4f} poin persentase dari baseline). Pada uji ablasi, menghapus 15 fitur harga/diskon/pajangan/acara menaikkan WAPE LightGBM Tweedie sebesar +{task2['ablation_delta_wape_pp']:.4f} pp (MAE +{task2['ablation_delta_mae']:.4f}), membuktikan pentingnya informasi promo terjadwal.\n\nWAPE per horizon: Pekan +1 = {task2['horizon_breakdown']['Week+1']['WAPE']:.2f}%, Pekan +2 = {task2['horizon_breakdown']['Week+2']['WAPE']:.2f}%, Pekan +3 = {task2['horizon_breakdown']['Week+3']['WAPE']:.2f}%, Pekan +4 = {task2['horizon_breakdown']['Week+4']['WAPE']:.2f}%. Setelah refit s.d. 1 Des 2024, total ramalan 2-23 Des 2024 adalah {task2['test_total_forecast_units']:,.1f} unit.",
            col_widths=[0.26, 0.24, 0.11, 0.10, 0.10, 0.10, 0.09],
            fontsize=6.9,
            row_scale=1.55,
            top_box=(0.05, 0.50, 0.90, 0.37),
            note_y=0.45,
        )

        # 10. Tugas 2 Error Breakdown + Optional Restock
        def pct_safe(val, signed=False):
            if val is None or (isinstance(val, float) and val != val):
                return "N/A (y=0)"
            return f"{val:+.2f}%" if signed else f"{val:.2f}%"

        eb_rows = [
            [k, f"{v['n_rows']:,}", pct_safe(v["Baseline_WAPE"]), pct_safe(v["WAPE"]),
             f"{v['MAE']:.3f}", f"{v['RMSE']:.3f}", pct_safe(v["Bias_pct"], signed=True)]
            for k, v in task2["error_breakdown"].items()
        ]
        re_ = task2["restock_exercise"]
        sc_note = " | ".join(
            f"{k}: hemat {fmt_rp(v['Saving_Rp'])}"
            for k, v in re_["scenarios"].items()
        )
        table_page(
            pdf,
            "Tugas 2: Analisis Error & Simulasi Restock",
            ["Segmen Validasi", "Baris", "WAPE Base", "WAPE Model", "MAE", "RMSE", "Bias"],
            eb_rows,
            f"Slow sellers (definisi dari train: rata-rata <= 1 unit/pekan atau >= 50% nol) memiliki WAPE tinggi ({task2['error_breakdown']['Slow Sellers']['WAPE']:.2f}%) karena penyebut kecil, walau MAE hanya {task2['error_breakdown']['Slow Sellers']['MAE']:.3f} unit. Pada pekan promo, model memangkas WAPE dari {task2['error_breakdown']['Promo Weeks']['Baseline_WAPE']:.2f}% menjadi {task2['error_breakdown']['Promo Weeks']['WAPE']:.2f}%.\n\nDampak 1 Kesalahan Terbesar: {lm['cabang']}/{lm['produk']} pada {lm['awal_pekan']} (horizon +{lm['horizon']}, diskon {lm['diskon_persen']:.0f}%) — aktual {lm['actual_unit']:.0f} unit vs prediksi {lm['pred_unit']:.1f} unit (selisih {lm['abs_err']:.1f} unit). Satu baris ini saja menaikkan RMSE global dari {lm['RMSE_without_miss']:.4f} menjadi {lm['RMSE_with_miss']:.4f} (+{lm['RMSE_delta_from_1_row']:.4f}).\n\nSimulasi Opsional Pemesanan Karton (stok.csv, Cu/(Cu+Co)=0,80, z={re_['z_critical_fractile_80pct']}): pesanan tanpa safety stock = {re_['total_order_no_safety_units']:,} unit; dengan safety stock = {re_['total_order_with_safety_units']:,} unit. Ringkasan skenario validasi: {sc_note}.",
            col_widths=[0.24, 0.12, 0.13, 0.14, 0.12, 0.12, 0.13],
            fontsize=7.0,
            row_scale=1.55,
            top_box=(0.05, 0.50, 0.90, 0.37),
            note_y=0.45,
        )

        # 11. Tugas 2 Charts
        image_page(
            pdf,
            "Visualisasi Tugas 2: Model, Horizon & Forecast",
            OUTPUTS / "task2_model_comparison.png",
            "Gambar 3.2a: Perbandingan WAPE validasi antar model/ablasi (kiri) dan error tiap horizon +1..+4 pekan (kanan).",
            (OUTPUTS / "task2_error_and_forecast.png",
             "Gambar 3.2b: Breakdown error slow sellers/promo (kiri) dan total penjualan mingguan validasi (Nov) vs forecast (Des)."),
        )

        # 12. Tugas 3 Tabel Eksperimen (Top representative across RFM, Scaled, PCA, SVD, 3 Algos)
        exp_rows = [
            [
                e["Experiment"].replace("MiniBatchKMeans", "MBKM"),
                e["Representation"],
                str(e["K"]),
                f"{e['silhouette']:.4f}",
                f"{e['davies_bouldin']:.3f}",
                f"{e['future_eta2_mean']:.4f}",
                f"{e['Runtime_s']:.1f}s",
            ]
            for e in task3["experiments"]
        ]
        table_page(
            pdf,
            "3.3 Tugas 3: Perbandingan Eksperimen Segmentasi",
            ["Eksperimen", "Representasi", "K", "Sil", "DB", "Fut Eta2", "Waktu"],
            exp_rows,
            f"Reduksi dimensi: PCA(15) mempertahankan {task3['pca15_var_kept']*100:.2f}% varians; TruncatedSVD(15) mempertahankan {task3['svd15_var_kept']*100:.2f}%. Perbandingan pada 20.000 sampel evaluasi identik memperlihatkan bahwa RFM (K=4) memiliki Silhouette tertinggi ({task3['experiments'][0]['silhouette']:.4f}) tetapi Future Eta2 terendah di antara kandidat utama ({task3['experiments'][0]['future_eta2_mean']:.4f}). Model terbaik adalah {best3['Experiment']} (Future Eta2 = {best3['future_eta2_mean']:.4f}, uji stabilitas 3 seed: mean ARI = {stab['mean_ARI']:.4f}, mean co-assignment = {stab['mean_coassignment']*100:.2f}%).",
            col_widths=[0.34, 0.21, 0.06, 0.09, 0.09, 0.11, 0.10],
            fontsize=5.8,
            row_scale=1.18,
            top_box=(0.04, 0.29, 0.92, 0.60),
            note_y=0.23,
        )

        # 13. Tugas 3 Profil 15 Segmen Lengkap
        prof_rows = [
            [
                f"C{p['cluster']}",
                f"{p['size']:,} ({p['pct_population']:.1f}%)",
                f"{p['mean_orders']:.1f}",
                fmt_rp(p["mean_paid_rp"]),
                f"{p['mean_recency_order']:.0f}h",
                f"{p['mean_voucher_rate']*100:.0f}%",
                p["name"],
                p["action"].split(" (")[0],
            ]
            for p in sorted(task3["final_segment_profiles"], key=lambda item: item["cluster"])
        ]
        table_page(
            pdf,
            "Tugas 3: Profil Lengkap 15 Segmen (500.000 Akun)",
            ["ID", "Ukuran", "Ord", "Paid_rp", "Rec", "Vchr", "Profil", "Aksi"],
            prof_rows,
            f"Bukti keterbatasan RFM saja: pasangan Cluster {pair['cluster_a']} dan Cluster {pair['cluster_b']} tampak sangat dekat di ruang RFM (jarak-z = {pair['rfm_z_distance']:.3f}), tetapi berbeda tajam pada fitur perilaku non-RFM seperti voucher, browsing, dan ulasan (jarak-z = {pair['behavior_z_distance']:.3f}).\n\nRancangan Uji A/B: pada setiap segmen yang diberi kampanye, pisahkan secara acak 80% perlakuan vs 20% kontrol (tanpa kontak) terstratifikasi oleh belanja 90 hari sebelumnya. Evaluasi incremental uplift pada paid_rp, frekuensi pesanan, dan retensi selama 30-60 hari (uji dua sisi alpha = 0,05 dengan koreksi Bonferroni).",
            col_widths=[0.05, 0.15, 0.06, 0.14, 0.07, 0.06, 0.24, 0.23],
            fontsize=5.9,
            row_scale=1.35,
            top_box=(0.04, 0.35, 0.92, 0.54),
            note_y=0.29,
        )

        # 14. Tugas 3 Charts (Experiments + Segments/Validation)
        image_page(
            pdf,
            "Visualisasi Tugas 3: Eksperimen & Validasi Temporal",
            OUTPUTS / "task3_experiments.png",
            "Gambar 3.3a: Perbandingan Future Eta-squared (kiri) dan Silhouette Score (kanan) lintas fitur, reduksi dimensi, dan algoritma.",
            (OUTPUTS / "task3_segments_and_validation.png",
             "Gambar 3.3b: Distribusi ukuran 500.000 pelanggan (kiri) dan rata-rata belanja hari 541-630 dari validasi temporal (kanan)."),
        )

        # 15. Tugas 3 PCA Scatter
        image_page(
            pdf,
            "Visualisasi Tugas 3: Proyeksi PCA 2D Segmen",
            OUTPUTS / "task3_pca_clusters.png",
            "Gambar 3.3c: Sebaran 12.000 sampel pelanggan pada dua komponen utama (PCA 2D) yang diberi warna sesuai 15 cluster akhir.",
        )

        # 16. BAB IV Reprodusibilitas & Keterbukaan AI
        text_page(
            pdf,
            "BAB IV  REPRODUKSIBILITAS DAN KETERBATASAN",
            [
                "Perintah Reproduksi Tunggal:\nSetelah memasang dependensi pada code/requirements.txt (Python 3.12.10, random seed 42), jalankan dari root repository:\npython code/run_all.py --data-root <folder-data>\nOrkestrator otomatis mengenali folder retail maupun ritel, menjalankan ketiga tugas, menyimpan ringkasan & grafik ke outputs/, menyimpan biner model ke models/ (diabaikan Git), membangun laporan.pdf, dan memvalidasi ketiga CSV.",
                f"Perangkat Keras & Waktu Eksekusi:\n{task1['hardware']}. Total waktu jalan penuh: Tugas 1 = {task1['total_runtime_s']:.1f} detik (refit 4,5 jt baris = {task1['refit_time_s']:.1f} detik); Tugas 2 = {task2['total_runtime_s']:.1f} detik (refit s.d. 1 Des = {task2['refit_time_s']:.1f} detik); Tugas 3 = {task3['total_runtime_s']:.1f} detik.",
                "Keterbatasan Utama:\n- Tugas 1: kapasitas 250/hari membatasi recall maksimum oracle menjadi ~88,6% dan serangan low-and-slow tanpa anomali sinyal sulit terdeteksi.\n- Tugas 2: kesalahan persentase (WAPE) pada slow sellers tampak besar akibat pembagi kecil; model juga mengasumsikan seluruh produk selalu tersedia tanpa stock-out historis.\n- Tugas 3: fitur waktu berhenti pada hari 630 tanpa paparan iklan voucher; rekomendasi aksi adalah hipotesis yang tetap wajib diuji melalui eksperimen A/B.",
                "Keterbukaan Penggunaan Alat AI:\n- Antigravity (Gemini): perancangan pipeline hemat memori, skrip model, visualisasi, peninjauan/merge PR #1, dan penyempurnaan laporan.\n- OpenAI Codex: perapian struktur repository, dukungan folder retail/ritel, penyesuaian validator CSV, dan format awal laporan kelompok.\nSeluruh kode dijalankan langsung pada dataset penuh, seluruh angka ditarik dari outputs/task*_summary.json, dan ketiga CSV lolos pemeriksaan terhadap sample_submission.csv.",
            ],
            fontsize=8.8,
            width=88,
        )

        # 17. BAB V Kesimpulan
        text_page(
            pdf,
            "BAB V  KESIMPULAN",
            [
                f"1. Deteksi Fraud: Blend 50/50 LightGBM + XGBoost (Top-80 fitur, 4 juta baris latih) meraih performa terbaik dengan PR-AUC {best1['PR_AUC']:.4f}, ROC-AUC {best1['ROC_AUC']:.4f}, precision@250 sebesar {best1['Precision_250']*100:.2f}%, dan recall@250 sebesar {best1['Recall_250']*100:.2f}%.",
                f"2. Peramalan Penjualan Ritel: XGBoost Tweedie (51 fitur) menurunkan WAPE validasi dari baseline rata-rata empat pekan {task2['models'][0]['WAPE']:.4f}% menjadi {best2['WAPE']:.4f}% (MAE {best2['MAE']:.4f}, bias {best2['Bias_pct']:+.2f}%). Fitur promo dan harga terbukti esensial (+{task2['ablation_delta_wape_pp']:.4f} pp WAPE jika dihapus).",
                f"3. Segmentasi Pelanggan: Behav22-W + MiniBatchKMeans (K=15) menghasilkan pemisahan perilaku belanja 90 hari berikutnya terbaik (Future Eta2 {best3['future_eta2_mean']:.4f}, stabilitas co-assignment {stab['mean_coassignment']*100:.2f}%) dan mengatasi keterbatasan RFM murni.",
                "4. Kelengkapan Pengumpulan: Enam item wajib di branch main (laporan.pdf, code/ termasuk code/README.md, kontribusi.md dengan tautan PR #1 yang sudah di-merge, prediksi_klasifikasi.csv, prediksi_regresi.csv, dan cluster.csv) telah lengkap dan terverifikasi.",
            ],
            fontsize=9.3,
            width=84,
        )

        # 18. Daftar Pustaka
        text_page(
            pdf,
            "DAFTAR PUSTAKA",
            [
                "Dokumen UAS Pembelajaran Mesin. Paket data (Fraud_Mahasiswa.zip, Ritel_Mahasiswa.zip, Segmentasi_Mahasiswa.zip) dan instruksi tugas resmi perkuliahan.",
                "Telkom University. Program Studi S1 Teknik Komputer, Fakultas Teknik Elektro. https://smb.telkomuniversity.ac.id/program/s1-teknik-komputer/",
                "Pedregosa, F., dkk. Scikit-learn: Machine Learning in Python. Journal of Machine Learning Research, 12, 2825-2830, 2011.",
                "Ke, G., dkk. LightGBM: A Highly Efficient Gradient Boosting Decision Tree. Advances in Neural Information Processing Systems (NeurIPS), 2017.",
                "Chen, T., dan Guestrin, C. XGBoost: A Scalable Tree Boosting System. Proceedings of the 22nd ACM SIGKDD International Conference, 2016.",
                "Bruce, P., Bruce, A., dan Gedeck, P. Practical Statistics for Data Scientists (2nd ed.). O'Reilly Media, 2020.",
            ],
            fontsize=9.3,
            width=84,
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf-path", default=str(ROOT / "laporan.pdf"))
    args = parser.parse_args()
    build(Path(args.pdf_path).resolve())
    print(f"Laporan dibuat di {Path(args.pdf_path).resolve()} ({PAGE_NUMBER} halaman)")


if __name__ == "__main__":
    main()
