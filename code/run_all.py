"""Reproduce the three UAS tasks from the extracted datasets.

The raw datasets stay outside the repository. The orchestrator accepts both
the supplied folder name ``retail`` and the name used by the upstream work,
``ritel``.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


def find_task_dir(data_root: Path, roots: tuple[str, ...], marker: str) -> Path:
    for root_name in roots:
        base = data_root / root_name
        if not base.exists():
            continue
        for current, _, files in os.walk(base):
            if marker in files:
                return Path(current)
    names = ", ".join(roots)
    raise FileNotFoundError(f"Tidak menemukan {marker} di bawah {names} pada {data_root}")


def run_step(command: list[str], title: str) -> None:
    print(f"\n{'=' * 76}\n{title}\n{'=' * 76}", flush=True)
    result = subprocess.run(command)
    if result.returncode:
        raise SystemExit(f"Langkah gagal: {title} (exit code {result.returncode})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Jalankan seluruh pipeline UAS ML")
    parser.add_argument(
        "--data-root",
        required=True,
        help="Folder induk hasil ekstraksi yang berisi fraud, retail/ritel, dan segmentasi",
    )
    parser.add_argument(
        "--skip-tasks",
        nargs="*",
        default=[],
        help="Nomor tugas yang dilewati, misalnya 1 2",
    )
    args = parser.parse_args()

    repo_dir = Path(__file__).resolve().parents[1]
    code_dir = Path(__file__).resolve().parent
    output_dir = repo_dir / "outputs"
    model_dir = repo_dir / "models"
    data_root = Path(args.data_root).expanduser().resolve()
    python = sys.executable

    if "1" not in args.skip_tasks:
        fraud_dir = find_task_dir(data_root, ("fraud",), "fitur.csv")
        run_step(
            [
                python,
                str(code_dir / "task1_fraud.py"),
                "--data-dir",
                str(fraud_dir),
                "--out-dir",
                str(output_dir),
                "--model-dir",
                str(model_dir),
                "--sub-path",
                str(repo_dir / "prediksi_klasifikasi.csv"),
            ],
            "TUGAS 1: DETEKSI FRAUD",
        )

    if "2" not in args.skip_tasks:
        retail_dir = find_task_dir(data_root, ("retail", "ritel"), "train.csv")
        run_step(
            [
                python,
                str(code_dir / "task2_ritel.py"),
                "--data-dir",
                str(retail_dir),
                "--out-dir",
                str(output_dir),
                "--model-dir",
                str(model_dir),
                "--sub-path",
                str(repo_dir / "prediksi_regresi.csv"),
            ],
            "TUGAS 2: PERAMALAN PENJUALAN RITEL",
        )

    if "3" not in args.skip_tasks:
        segment_dir = find_task_dir(data_root, ("segmentasi",), "customers.parquet")
        run_step(
            [
                python,
                str(code_dir / "task3_segmentasi.py"),
                "--data-dir",
                str(segment_dir),
                "--out-dir",
                str(output_dir),
                "--model-dir",
                str(model_dir),
                "--sub-path",
                str(repo_dir / "cluster.csv"),
            ],
            "TUGAS 3: SEGMENTASI PELANGGAN",
        )

    run_step(
        [
            python,
            str(code_dir / "build_report.py"),
            "--pdf-path",
            str(repo_dir / "laporan.pdf"),
        ],
        "MEMBANGUN LAPORAN.PDF",
    )
    run_step(
        [
            python,
            str(code_dir / "validate_submissions.py"),
            "--repo-dir",
            str(repo_dir),
            "--data-root",
            str(data_root),
        ],
        "MEMERIKSA TIGA CSV PENGUMPULAN",
    )


if __name__ == "__main__":
    main()
