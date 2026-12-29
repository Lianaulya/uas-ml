"""Build the Indonesian UAS report from the saved experiment summaries."""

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


def wrapped(text: str, width: int = 104) -> str:
    lines: list[str] = []
    for part in text.split("\n"):
        lines.extend(textwrap.wrap(part, width=width, break_long_words=False) or [""])
    return "\n".join(lines)


def save_page(pdf: PdfPages, fig, show_number: bool = True) -> None:
    global PAGE_NUMBER
    PAGE_NUMBER += 1
    if show_number:
        fig.text(0.50, 0.035, str(PAGE_NUMBER), fontsize=8.5, ha="center", va="bottom")
    pdf.savefig(fig)
    plt.close(fig)


def cover_page(pdf: PdfPages) -> None:
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.text(0.50, 0.79, "UNIVERSITAS TELKOM", fontsize=17, fontweight="bold", ha="center")
    fig.text(0.50, 0.75, "FAKULTAS TEKNIK ELEKTRO", fontsize=12, ha="center")
    fig.text(0.50, 0.72, "PROGRAM STUDI S1 TEKNIK KOMPUTER", fontsize=12, ha="center")
    fig.text(0.50, 0.58, "LAPORAN UJIAN AKHIR SEMESTER", fontsize=16, fontweight="bold", ha="center")
    fig.text(0.50, 0.53, "PEMBELAJARAN MESIN", fontsize=15, fontweight="bold", ha="center")
    fig.text(0.50, 0.38, "Disusun oleh", fontsize=11, ha="center")
    fig.text(0.50, 0.34, "Ghavind Azzarya", fontsize=11, ha="center")
    fig.text(0.50, 0.31, "101032300012", fontsize=11, ha="center")
    fig.text(0.50, 0.27, "Muammar Yaldi Fadhil", fontsize=11, ha="center")
    fig.text(0.50, 0.24, "101032300019", fontsize=11, ha="center")
    fig.text(0.50, 0.12, "2026", fontsize=11, ha="center")
    save_page(pdf, fig, show_number=False)


def contents_page(pdf: PdfPages) -> None:
    text_page(
        pdf,
        "DAFTAR ISI",
        [
            "ABSTRAK ........................................................................................................ 3",
            "BAB I PENDAHULUAN ....................................................................................... 4",
            "BAB II METODOLOGI .......................................................................................... 5",
            "BAB III HASIL DAN PEMBAHASAN .................................................................... 6",
            "BAB IV REPRODUKSIBILITAS DAN KETERBATASAN ........................................ 15",
            "BAB V KESIMPULAN ........................................................................................... 16",
            "DAFTAR PUSTAKA ............................................................................................... 17",
        ],
    )


def text_page(pdf: PdfPages, title: str, paragraphs: list[str], fontsize: float = 9.4) -> None:
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.subplots_adjust(left=0.09, right=0.93, top=0.91, bottom=0.08)
    fig.text(0.09, 0.95, title, fontsize=16, fontweight="bold", va="top")
    y = 0.90
    for paragraph in paragraphs:
        body = wrapped(paragraph)
        fig.text(0.09, y, body, fontsize=fontsize, va="top", linespacing=1.35)
        y -= 0.045 + 0.020 * (body.count("\n"))
    save_page(pdf, fig)


def table_page(
    pdf: PdfPages,
    title: str,
    columns: list[str],
    rows: list[list[str]],
    note: str,
    col_widths: list[float] | None = None,
) -> None:
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.subplots_adjust(left=0.06, right=0.94, top=0.90, bottom=0.12)
    fig.text(0.06, 0.95, title, fontsize=16, fontweight="bold", va="top")
    ax = fig.add_axes([0.06, 0.43, 0.88, 0.40])
    ax.axis("off")
    table = ax.table(
        cellText=rows,
        colLabels=columns,
        loc="center",
        cellLoc="left",
        colWidths=col_widths,
    )
    table.auto_set_font_size(False)
    table.set_fontsize(7.0)
    table.scale(1.0, 1.55)
    for (row, _), cell in table.get_celld().items():
        if row == 0:
            cell.set_facecolor("#d9eaf7")
            cell.set_text_props(weight="bold")
    fig.text(0.06, 0.33, wrapped(note, 88), fontsize=9.2, va="top", linespacing=1.35)
    save_page(pdf, fig)


def image_page(pdf: PdfPages, title: str, image_path: Path, caption: str) -> None:
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.subplots_adjust(left=0.08, right=0.92, top=0.91, bottom=0.08)
    fig.text(0.08, 0.95, title, fontsize=16, fontweight="bold", va="top")
    image = plt.imread(image_path)
    ax = fig.add_axes([0.08, 0.28, 0.84, 0.58])
    ax.imshow(image)
    ax.axis("off")
    fig.text(0.08, 0.20, wrapped(caption, 112), fontsize=9.2, va="top", linespacing=1.35)
    save_page(pdf, fig)


def compact_model_name(name: str) -> str:
    if name.startswith("SGD Logistic"):
        return "SGD Logistic"
    if name.startswith("LightGBM Base 80"):
        return "LightGBM Base 80"
    if name.startswith("LightGBM All 512"):
        return "LightGBM All 512"
    if name.startswith("LightGBM Top-80 (resamp"):
        return "LightGBM Top 80 Resamp"
    if name.startswith("LightGBM Top-80 (FULL"):
        return "LightGBM Top 80 Full"
    if name.startswith("XGBoost Top-80"):
        return "XGBoost Top 80"
    if name.startswith("Blend (50% LGB + 50% XGB"):
        return "Blend LGB + XGB"
    if name.startswith("Baseline"):
        return "Baseline 4-week avg"
    if name.startswith("LightGBM Tweedie (NO Promo/Price"):
        return "LightGBM Tweedie, no promo"
    if name.startswith("LightGBM Tweedie"):
        return "LightGBM Tweedie"
    if name.startswith("XGBoost Tweedie"):
        return "XGBoost Tweedie"
    if name.startswith("LightGBM Poisson"):
        return "LightGBM Poisson"
    if name.startswith("Blend (50% LGB Tweedie"):
        return "Blend LGB + XGB"
    replacements = {
        " (FULL 4M, iter=221)": "",
        " (FULL 4M, iter=273)": "",
        " (Top-80 FULL 4M)": "",
        " (best_iter=169)": "",
        " (best_iter=699)": "",
        " (best_iter=259)": "",
    }
    for old, new in replacements.items():
        name = name.replace(old, new)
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

    with PdfPages(pdf_path) as pdf:
        pdf.infodict()["Title"] = "Laporan Ujian Akhir Semester Pembelajaran Mesin"
        pdf.infodict()["Author"] = "Ghavind Azzarya dan Muammar Yaldi Fadhil"
        pdf.infodict()["Subject"] = "UAS Pembelajaran Mesin Program Studi S1 Teknik Komputer"
        cover_page(pdf)
        contents_page(pdf)
        text_page(
            pdf,
            "ABSTRAK",
            [
                "Laporan ini membahas tiga penerapan pembelajaran mesin pada data fraud, penjualan ritel, dan pelanggan. Setiap tugas memakai pembagian waktu agar fitur pelatihan tidak mengambil informasi dari periode yang akan dinilai.",
                "Pada deteksi fraud, blend LightGBM dan XGBoost mencapai precision 0,3132 pada antrean 250 transaksi per hari. Pada peramalan penjualan, XGBoost Tweedie menghasilkan WAPE 25,4504 persen, lebih rendah daripada baseline rata-rata empat minggu sebesar 38,0364 persen. Pada segmentasi, MiniBatchKMeans dengan 15 cluster dipilih setelah membandingkan beberapa representasi fitur, metode, seed, dan perilaku pelanggan pada periode berikutnya.",
                "Kata kunci: pembelajaran mesin, deteksi fraud, peramalan penjualan, segmentasi pelanggan.",
            ],
            fontsize=10,
        )

        text_page(
            pdf,
            "BAB I PENDAHULUAN",
            [
                "Pembelajaran mesin digunakan untuk menemukan pola dari data dan membantu pengambilan keputusan. Laporan ini menerapkan konsep tersebut pada tiga kebutuhan yang berbeda, yaitu penyaringan transaksi fraud, peramalan unit penjualan, dan pengelompokan pelanggan berdasarkan perilaku.",
                "Tujuan pengerjaan adalah membangun pipeline yang dapat dijalankan ulang, menjaga pembagian waktu, membandingkan model dengan metrik yang sesuai, serta menghasilkan berkas CSV mengikuti sample_submission.csv. Pembahasan juga mencatat batas kapasitas pemeriksaan fraud, perbedaan kinerja berdasarkan horizon penjualan, dan kestabilan segmentasi.",
                "Ruang lingkup laporan mencakup data train, validation, dan test yang disediakan pada paket tugas. Label test tidak digunakan untuk menghitung metrik karena label tersebut disimpan oleh pengajar.",
            ],
        )

        audit = task3["audit"]
        text_page(
            pdf,
            "BAB II METODOLOGI",
            [
                f"Fraud menggunakan {task1['train_rows']:,} baris train, {task1['val_rows']:,} baris validation, dan {task1['test_rows']:,} baris test. Data train mencakup hari 1 sampai 160, validation hari 161 sampai 180, dan test hari 181 sampai 200.",
                f"Peramalan ritel menggunakan {task2['train_rows']:,} baris train, {task2['val_rows']:,} baris validation, dan {task2['test_rows']:,} baris test. Evaluasi dilakukan pada empat pekan validation dengan riwayat penjualan sebelum pekan yang diprediksi.",
                f"Segmentasi memeriksa {audit['raw_customers']:,} pelanggan, {audit['raw_orders']:,} transaksi, {audit['raw_browsing_events']:,} interaksi browsing, dan {audit['raw_reviews']:,} ulasan. Rekonsiliasi sumber menghasilkan paid_rp yang sama dan {audit['paid_formula_mismatches']} ketidaksesuaian rumus pembayaran.",
                "Pembagian waktu menjaga agar fitur pelatihan tidak mengambil informasi dari periode yang dinilai. Label test disimpan oleh pengajar, jadi metrik laporan berasal dari data validasi.",
            ],
        )

        fraud_rows = []
        for row in task1["models"]:
            fraud_rows.append(
                [
                    compact_model_name(row["Model"]),
                    str(row["Features"]),
                    f"{row['PR_AUC']:.4f}",
                    f"{row['ROC_AUC']:.4f}",
                    f"{row['Precision_250']:.4f}",
                    f"{row['Recall_250']:.4f}",
                ]
            )
        table_page(
            pdf,
            "BAB III HASIL DAN PEMBAHASAN",
            ["Model", "Fitur", "PR-AUC", "ROC-AUC", "P@250", "R@250"],
            fraud_rows,
            f"Model akhir memakai rata-rata probabilitas LightGBM dan XGBoost dari 80 fitur terpilih. Pada antrean 250 transaksi per hari, model menangkap {best1['TP_caught']:,} fraud dari {task1['val_fraud']:,} fraud validation. Precision {best1['Precision_250']:.4f} berarti sekitar {best1['Precision_250'] * 100:.1f} persen transaksi yang diperiksa benar-benar fraud.",
            [0.34, 0.11, 0.14, 0.14, 0.13, 0.14],
        )

        text_page(
            pdf,
            "Tugas 1 Deteksi Fraud",
            [
                f"Kapasitas 250 transaksi per hari menjadi batas operasional. Pada kapasitas ini precision {best1['Precision_250']:.4f} dan recall {best1['Recall_250']:.4f}. Menaikkan kapasitas menjadi 400 meningkatkan recall menjadi 0.3720, tetapi jumlah false alarm juga bertambah.",
                f"Contoh false alarm berada pada event_id {task1['false_alarm_example']['event_id']}. Probabilitasnya {task1['false_alarm_example']['predicted_prob']:.5f}, sehingga masuk antrean meskipun label validation menunjukkan non-fraud.",
                f"Contoh kasus yang terlewat berada pada event_id {task1['missed_case_example']['event_id']}. Labelnya fraud, tetapi probabilitas hanya {task1['missed_case_example']['predicted_prob']:.5f} dan peringkat hariannya {task1['missed_case_example']['rank_in_day']:,}.",
                "Hasil ini menunjukkan bahwa kapasitas pemeriksaan menentukan kompromi antara fraud yang ditemukan dan jumlah transaksi normal yang ikut diperiksa.",
            ],
        )
        image_page(
            pdf,
            "Visualisasi Tugas 1",
            OUTPUTS / "task1_model_comparison.png",
            "Perbandingan model pada validation. PR-AUC, ROC-AUC, dan precision pada kapasitas 250 dipakai bersama karena fraud memiliki proporsi kelas positif yang kecil.",
        )

        retail_rows = []
        for row in task2["models"]:
            retail_rows.append(
                [
                    compact_model_name(row["Model"]),
                    compact_feature_name(row["Features"]),
                    f"{row['WAPE']:.4f}%",
                    f"{row['MAE']:.4f}",
                    f"{row['RMSE']:.4f}",
                    f"{row['Bias_pct']:+.2f}%",
                ]
            )
        table_page(
            pdf,
            "Tugas 2 Peramalan Penjualan Ritel",
            ["Model", "Fitur", "WAPE", "MAE", "RMSE", "Bias"],
            retail_rows,
            f"Baseline rata-rata empat minggu memiliki WAPE {task2['models'][0]['WAPE']:.4f}%. XGBoost Tweedie menjadi model terbaik dengan WAPE {best2['WAPE']:.4f}%, MAE {best2['MAE']:.4f}, dan bias {best2['Bias_pct']:+.2f}%. WAPE lebih kecil berarti total ramalan lebih dekat ke total penjualan validation.",
            [0.32, 0.20, 0.13, 0.12, 0.12, 0.11],
        )

        text_page(
            pdf,
            "Analisis Tugas 2",
            [
                f"Model memakai 51 fitur yang mencakup kalender, harga, promosi, dan riwayat penjualan. Menghapus kelompok fitur promo dan harga menaikkan WAPE sebesar {task2['ablation_delta_wape_pp']:.4f} poin persentase, sehingga informasi tersebut berpengaruh pada ramalan.",
                f"WAPE per horizon adalah {task2['horizon_breakdown']['Week+1']['WAPE']:.4f}% untuk pekan pertama, {task2['horizon_breakdown']['Week+2']['WAPE']:.4f}% untuk pekan kedua, {task2['horizon_breakdown']['Week+3']['WAPE']:.4f}% untuk pekan ketiga, dan {task2['horizon_breakdown']['Week+4']['WAPE']:.4f}% untuk pekan keempat.",
                f"Kesalahan terbesar muncul pada slow sellers. Kelompok ini memiliki WAPE {task2['error_breakdown']['Slow Sellers']['WAPE']:.3f}% dengan 156 baris validation. Nilai aktual yang kecil membuat sedikit selisih unit menghasilkan persentase kesalahan yang besar.",
                "CSV prediksi mempertahankan ID dari sample_submission.csv dan membatasi unit ramalan pada nilai nonnegatif.",
            ],
        )
        image_page(
            pdf,
            "Visualisasi Tugas 2",
            OUTPUTS / "task2_model_comparison.png",
            "Perbandingan baseline, LightGBM, XGBoost, Poisson, ablasi fitur, dan blend pada validation.",
        )

        text_page(
            pdf,
            "Tugas 3 Segmentasi Pelanggan",
            [
                f"Fitur RFM dan fitur perilaku dibentuk dari transaksi, browsing, dan ulasan. Pipeline menghasilkan {task3['n_rfm_features']} fitur RFM dan {task3['n_eng_features']} fitur perilaku.",
                f"Eksperimen membandingkan beberapa jumlah cluster dan metode. Eksperimen terpilih adalah {best3['Experiment']} dengan silhouette {best3['silhouette']:.4f}. Validasi temporal memberikan eta-squared rata-rata {best3['future_eta2_mean']:.4f} untuk jumlah pesanan, nilai pembayaran, dan hari aktif pada hari 541 sampai 630.",
                f"Uji tiga seed menghasilkan mean ARI {task3['stability_3seed']['mean_ARI']:.4f} dan mean co-assignment {task3['stability_3seed']['mean_coassignment']:.4f}. Hasil ini dipakai sebagai pemeriksaan kestabilan label.",
                "Seluruh pelanggan dipertahankan saat penggabungan fitur. Pelanggan tanpa transaksi tetap masuk ke hasil dan memperoleh label cluster.",
            ],
        )

        profile_rows = []
        for profile in sorted(task3["final_segment_profiles"], key=lambda item: item["size"], reverse=True)[:8]:
            profile_rows.append(
                [
                    str(profile["cluster"]),
                    f"{profile['size']:,}",
                    f"{profile['pct_population']:.2f}%",
                    f"{profile['mean_orders']:.2f}",
                    f"{profile['mean_recency_order']:.1f}",
                    profile["name"],
                ]
            )
        table_page(
            pdf,
            "Profil dan Aksi Segmentasi",
            ["Cluster", "Pelanggan", "Populasi", "Rata-rata pesanan", "Jarak beli terakhir", "Profil"],
            profile_rows,
            "Nama segmen digunakan untuk membaca pola hasil. Eksperimen pemasaran dapat menguji aksi berikutnya. Pelanggan loyal bernilai tinggi dapat menerima rekomendasi produk, pelanggan yang lama tidak berbelanja dapat menerima pengingat, dan akun tanpa transaksi dapat dikeluarkan dari kampanye agar biaya komunikasi tidak bertambah.",
            [0.10, 0.15, 0.14, 0.15, 0.18, 0.28],
        )
        image_page(
            pdf,
            "Visualisasi Tugas 3",
            OUTPUTS / "task3_segments_and_validation.png",
            "Ukuran segmen dan rata-rata belanja pada periode temporal berikutnya. Periode masa depan dipakai untuk memeriksa apakah perbedaan segmen terlihat pada perilaku berikutnya.",
        )

        text_page(
            pdf,
            "BAB IV REPRODUKSIBILITAS DAN KETERBATASAN",
            [
                "Dataset tidak disimpan di GitHub. Setelah dependensi pada code/requirements.txt terpasang, pipeline dapat dijalankan dengan python code/run_all.py --data-root <folder-data>.",
                "Orkestrator mencari folder retail maupun ritel, menjalankan tiga tugas, membuat laporan PDF, lalu memeriksa header, jumlah baris, urutan ID, nilai kosong, rentang probabilitas, unit negatif, dan label cluster.",
                "Keluaran yang dikumpulkan adalah laporan.pdf, prediksi_klasifikasi.csv, prediksi_regresi.csv, cluster.csv, code/, dan kontribusi.md. Folder data mentah, model hasil pelatihan, serta keluaran antara tetap diabaikan oleh Git.",
                "Identitas kedua anggota sudah dicantumkan pada laporan dan berkas kontribusi.",
            ],
        )

        text_page(
            pdf,
            "BAB V KESIMPULAN",
            [
                f"Deteksi fraud memilih blend LightGBM dan XGBoost. Pada kapasitas 250 pemeriksaan harian, model memperoleh precision {best1['Precision_250']:.4f} dan recall {best1['Recall_250']:.4f}.",
                f"Peramalan penjualan memperbaiki baseline empat minggu dari WAPE {task2['models'][0]['WAPE']:.4f}% menjadi {best2['WAPE']:.4f}% dengan XGBoost Tweedie.",
                f"Segmentasi pelanggan memilih MiniBatchKMeans dengan 15 cluster setelah membandingkan representasi fitur, jumlah cluster, metode, kestabilan seed, dan perilaku pada periode berikutnya.",
                "Ketiga hasil sudah memiliki format CSV sesuai sample_submission.csv. Kedua anggota akan menjelaskan interpretasi hasil model pada pemeriksaan lisan.",
            ],
        )

        text_page(
            pdf,
            "DAFTAR PUSTAKA",
            [
                "Dokumen UAS Pembelajaran Mesin. Paket data dan instruksi tugas yang disediakan pada perkuliahan.",
                "Telkom University. Program Studi S1 Teknik Komputer, Fakultas Teknik Elektro. https://smb.telkomuniversity.ac.id/program/s1-teknik-komputer/",
                "Pedregosa, F., dkk. Scikit-learn: Machine Learning in Python. Journal of Machine Learning Research, 12, 2825-2830, 2011.",
                "Ke, G., dkk. LightGBM: A Highly Efficient Gradient Boosting Decision Tree. Advances in Neural Information Processing Systems, 2017.",
                "Chen, T. dan Guestrin, C. XGBoost: A Scalable Tree Boosting System. Proceedings of the 22nd ACM SIGKDD International Conference, 2016.",
            ],
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf-path", default=str(ROOT / "laporan.pdf"))
    args = parser.parse_args()
    build(Path(args.pdf_path).resolve())
    print(f"Laporan dibuat di {Path(args.pdf_path).resolve()}")


if __name__ == "__main__":
    main()
