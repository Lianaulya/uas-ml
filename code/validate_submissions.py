"""Strict checks for the three CSV files required by the UAS document."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd


def find_sample(data_root: Path, folder_names: tuple[str, ...]) -> Path:
    for folder_name in folder_names:
        base = data_root / folder_name
        if not base.exists():
            continue
        for current, _, files in os.walk(base):
            if "sample_submission.csv" in files:
                return Path(current) / "sample_submission.csv"
    raise FileNotFoundError(f"sample_submission.csv tidak ditemukan di {folder_names}")


def validate_file(
    submission_path: Path,
    template_path: Path,
    id_column: str,
    value_column: str,
    expected_rows: int,
    mode: str,
) -> None:
    frame = pd.read_csv(submission_path)
    template = pd.read_csv(template_path, usecols=[id_column])

    expected_columns = [id_column, value_column]
    if list(frame.columns) != expected_columns:
        raise ValueError(f"Header {submission_path.name} tidak sesuai: {list(frame.columns)}")
    if len(frame) != expected_rows:
        raise ValueError(f"Jumlah baris {submission_path.name} tidak sesuai: {len(frame)}")
    if frame.isna().sum().sum():
        raise ValueError(f"{submission_path.name} memiliki nilai kosong")
    if not frame[id_column].is_unique:
        raise ValueError(f"ID ganda pada {submission_path.name}")

    actual_ids = frame[id_column].astype(str).to_numpy()
    expected_ids = template[id_column].astype(str).to_numpy()
    if not np.array_equal(actual_ids, expected_ids):
        raise ValueError(f"Urutan ID {submission_path.name} tidak sama dengan sample_submission.csv")

    values = frame[value_column].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"Nilai tak hingga pada {submission_path.name}")

    if mode == "probability":
        if not ((values >= 0).all() and (values <= 1).all()):
            raise ValueError("Probabilitas harus berada pada rentang 0 sampai 1")
    elif mode == "regression":
        if (values < 0).any():
            raise ValueError("Ramalan unit tidak boleh negatif")
    elif mode == "cluster":
        if not np.equal(values, np.floor(values)).all():
            raise ValueError("Label cluster harus berupa bilangan bulat")
        labels = values.astype(int)
        non_noise = np.unique(labels[labels != -1])
        noise_rate = float((labels == -1).mean())
        if not 2 <= len(non_noise) <= 30:
            raise ValueError(f"Jumlah cluster di luar rentang 2 sampai 30: {len(non_noise)}")
        if not ((non_noise >= 0).all() and (non_noise <= 9999).all()):
            raise ValueError("Label cluster di luar rentang 0 sampai 9999")
        if noise_rate > 0.10:
            raise ValueError("Proporsi noise cluster melebihi 10 persen")

    print(f"[OK] {submission_path.name}: {len(frame):,} baris")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-dir", required=True)
    parser.add_argument("--data-root", required=True)
    args = parser.parse_args()

    repo_dir = Path(args.repo_dir).resolve()
    data_root = Path(args.data_root).resolve()
    validate_file(
        repo_dir / "prediksi_klasifikasi.csv",
        find_sample(data_root, ("fraud",)),
        "event_id",
        "probability",
        500_000,
        "probability",
    )
    validate_file(
        repo_dir / "prediksi_regresi.csv",
        find_sample(data_root, ("retail", "ritel")),
        "id",
        "unit",
        128_000,
        "regression",
    )
    validate_file(
        repo_dir / "cluster.csv",
        find_sample(data_root, ("segmentasi",)),
        "customer_id",
        "cluster",
        500_000,
        "cluster",
    )
    print("Semua CSV pengumpulan lolos pemeriksaan.")


if __name__ == "__main__":
    main()
