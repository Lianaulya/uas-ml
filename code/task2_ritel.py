"""Task 2: Perencanaan Stok Ritel (Forecast 4 Pekan Sekaligus).

Reproduces strictly leak-free multi-horizon direct forecasting from ONE cutoff:
- Validation: cutoff Sunday 2024-11-03 (last train week 2024-10-28) -> predict 4..25 Nov 2024
- Test      : cutoff Sunday 2024-12-01 (last hist week 2024-11-25)  -> predict 2..23 Dec 2024
Outputs:
- prediksi_regresi.csv (header: id,unit, 128,000 rows)
- code/outputs/task2_summary.json
- code/outputs/task2_*.png
- code/models/task2_best_model.txt (or .joblib)
"""

import argparse
import json
import math
import os
import platform
import time
import warnings

import joblib
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import xgboost as xgb

warnings.filterwarnings("ignore")

SEED = 42
np.random.seed(SEED)


def compute_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.clip(np.asarray(y_pred, dtype=np.float64), 0.0, None)
    abs_err = np.abs(y_true - y_pred)
    sq_err = (y_true - y_pred) ** 2
    sum_true = y_true.sum()
    wape = 100.0 * abs_err.sum() / sum_true if sum_true > 0 else np.nan
    mae = float(abs_err.mean())
    rmse = float(np.sqrt(sq_err.mean()))
    bias_pct = 100.0 * (y_pred.sum() - sum_true) / sum_true if sum_true > 0 else np.nan
    rmsle = float(np.sqrt(np.mean((np.log1p(y_pred) - np.log1p(y_true)) ** 2)))
    return {
        "WAPE": round(float(wape), 4),
        "MAE": round(mae, 4),
        "RMSE": round(rmse, 4),
        "Bias_pct": round(float(bias_pct), 4),
        "RMSLE": round(rmsle, 4),
        "Total_Actual": round(float(sum_true), 2),
        "Total_Pred": round(float(y_pred.sum()), 2),
    }


def build_origin_features(hist_df: pl.DataFrame) -> pl.DataFrame:
    """Compute strictly backward-looking series & aggregate stats as of each week index `o`.

    Every row `(cabang, produk, o)` uses ONLY sales from weeks <= o.
    """
    hist_df = hist_df.sort(["cabang", "produk", "week_idx"])
    grp = ["cabang", "produk"]

    origin = hist_df.with_columns([
        pl.col("unit").cast(pl.Float32).alias("lag0"),
        pl.col("unit").shift(1).over(grp).cast(pl.Float32).alias("lag1"),
        pl.col("unit").shift(2).over(grp).cast(pl.Float32).alias("lag2"),
        pl.col("unit").shift(3).over(grp).cast(pl.Float32).alias("lag3"),
        pl.col("unit").rolling_mean(window_size=4, min_samples=1).over(grp).cast(pl.Float32).alias("avg4"),
        pl.col("unit").rolling_mean(window_size=8, min_samples=1).over(grp).cast(pl.Float32).alias("avg8"),
        pl.col("unit").rolling_mean(window_size=12, min_samples=1).over(grp).cast(pl.Float32).alias("avg12"),
        pl.col("unit").rolling_mean(window_size=26, min_samples=1).over(grp).cast(pl.Float32).alias("avg26"),
        pl.col("unit").rolling_std(window_size=4, min_samples=2).over(grp).fill_null(0).cast(pl.Float32).alias("std4"),
        pl.col("unit").rolling_std(window_size=12, min_samples=2).over(grp).fill_null(0).cast(pl.Float32).alias("std12"),
        pl.col("unit").rolling_max(window_size=12, min_samples=1).over(grp).cast(pl.Float32).alias("max12"),
        (pl.col("unit") == 0).cast(pl.Float32).rolling_mean(window_size=12, min_samples=1).over(grp).alias("zero_rate12"),
        pl.col("diskon_persen").rolling_mean(window_size=12, min_samples=1).over(grp).cast(pl.Float32).alias("hist_diskon12"),
        pl.col("harga_normal_rp").rolling_mean(window_size=12, min_samples=1).over(grp).cast(pl.Float32).alias("hist_harga12"),
        pl.col("pajangan_utama").rolling_mean(window_size=12, min_samples=1).over(grp).cast(pl.Float32).alias("hist_pajangan12"),
        # Ratio of unit sold during non-promo vs overall captured via EWM approximation
        pl.col("unit").ewm_mean(alpha=0.3, adjust=False).over(grp).cast(pl.Float32).alias("ewm03"),
        pl.col("unit").ewm_mean(alpha=0.1, adjust=False).over(grp).cast(pl.Float32).alias("ewm01"),
    ]).with_columns([
        (pl.col("avg4") - pl.col("avg12")).cast(pl.Float32).alias("trend_4_12"),
        (pl.col("avg4") / (pl.col("avg26") + 0.5)).cast(pl.Float32).alias("ratio_4_26"),
        (pl.col("avg12") / (pl.col("std12") + 1.0)).cast(pl.Float32).alias("cv_inv12"),
        pl.col("week_idx").cast(pl.Int16).alias("origin_idx"),
    ]).select([
        "cabang", "produk", "origin_idx",
        "lag0", "lag1", "lag2", "lag3",
        "avg4", "avg8", "avg12", "avg26",
        "std4", "std12", "max12", "zero_rate12",
        "ewm03", "ewm01", "trend_4_12", "ratio_4_26", "cv_inv12",
        "hist_diskon12", "hist_harga12", "hist_pajangan12",
    ])

    # Cross-sectional aggregates at origin_idx
    prod_agg = origin.group_by(["produk", "origin_idx"]).agg([
        pl.col("avg4").mean().cast(pl.Float32).alias("prod_avg4"),
        pl.col("avg12").mean().cast(pl.Float32).alias("prod_avg12"),
    ])
    branch_agg = origin.group_by(["cabang", "origin_idx"]).agg([
        pl.col("avg4").mean().cast(pl.Float32).alias("branch_avg4"),
        pl.col("avg12").mean().cast(pl.Float32).alias("branch_avg12"),
    ])
    origin = origin.join(prod_agg, on=["produk", "origin_idx"], how="left")
    origin = origin.join(branch_agg, on=["cabang", "origin_idx"], how="left")
    return origin


def build_seasonal_lag_table(full_hist: pl.DataFrame) -> pl.DataFrame:
    """Lag-52 seasonal reference (always known for 4-week-ahead forecasts)."""
    full_hist = full_hist.sort(["cabang", "produk", "week_idx"])
    grp = ["cabang", "produk"]
    ly = full_hist.select(["cabang", "produk", "week_idx", "unit", "diskon_persen", "pajangan_utama"]).with_columns([
        (pl.col("week_idx") + 52).cast(pl.Int16).alias("target_week_idx"),
        pl.col("unit").cast(pl.Float32).alias("unit_ly"),
        pl.col("diskon_persen").cast(pl.Float32).alias("diskon_ly"),
        pl.col("pajangan_utama").cast(pl.Float32).alias("pajangan_ly"),
    ]).with_columns([
        pl.col("unit").rolling_mean(window_size=3, center=True, min_samples=1).over(grp).cast(pl.Float32).alias("unit_ly_ma3"),
    ]).select(["cabang", "produk", "target_week_idx", "unit_ly", "unit_ly_ma3", "diskon_ly", "pajangan_ly"])
    return ly


def add_calendar_and_promo_features(df: pl.DataFrame) -> pl.DataFrame:
    """Add scheduled promo/price & calendar features known at prediction time."""
    return df.with_columns([
        (pl.col("harga_normal_rp") * (1.0 - pl.col("diskon_persen") / 100.0)).cast(pl.Float32).alias("harga_efektif"),
        (pl.col("harga_normal_rp") / (pl.col("hist_harga12") + 1.0)).cast(pl.Float32).alias("harga_ratio_hist"),
        (pl.col("diskon_persen") - pl.col("hist_diskon12")).cast(pl.Float32).alias("diskon_diff_hist"),
        ((pl.col("diskon_persen") > 0) | (pl.col("pajangan_utama") > 0) | (pl.col("acara_cabang") > 0)).cast(pl.Int8).alias("promo_any"),
        (pl.col("diskon_persen") * pl.col("pajangan_utama")).cast(pl.Float32).alias("diskon_x_pajangan"),
        (pl.col("diskon_persen") * pl.col("acara_cabang")).cast(pl.Float32).alias("diskon_x_acara"),
        (pl.col("pajangan_utama") * pl.col("acara_cabang")).cast(pl.Float32).alias("pajangan_x_acara"),
        pl.col("awal_pekan_dt").dt.week().cast(pl.Int16).alias("woy"),
        pl.col("awal_pekan_dt").dt.month().cast(pl.Int8).alias("month"),
        pl.col("awal_pekan_dt").dt.day().cast(pl.Int8).alias("day_of_month"),
        (pl.col("awal_pekan_dt").dt.month() == 12).cast(pl.Int8).alias("is_dec"),
        (pl.col("awal_pekan_dt").dt.month() == 11).cast(pl.Int8).alias("is_nov"),
    ]).with_columns([
        (2.0 * math.pi * pl.col("woy").cast(pl.Float32) / 52.0).sin().cast(pl.Float32).alias("sin_woy"),
        (2.0 * math.pi * pl.col("woy").cast(pl.Float32) / 52.0).cos().cast(pl.Float32).alias("cos_woy"),
        (pl.col("avg4") * (1.0 + pl.col("diskon_persen") / 100.0)).cast(pl.Float32).alias("avg4_x_diskon"),
    ])


FEATURE_COLS_ALL = [
    # Historical sales group
    "lag0", "lag1", "lag2", "lag3",
    "avg4", "avg8", "avg12", "avg26",
    "std4", "std12", "max12", "zero_rate12",
    "ewm03", "ewm01", "trend_4_12", "ratio_4_26", "cv_inv12",
    "prod_avg4", "prod_avg12", "branch_avg4", "branch_avg12",
    "unit_ly", "unit_ly_ma3", "diskon_ly", "pajangan_ly",
    # Scheduled price & promo group (ABLATION TARGET)
    "harga_normal_rp", "diskon_persen", "harga_efektif", "harga_ratio_hist",
    "diskon_diff_hist", "hist_diskon12", "hist_harga12", "hist_pajangan12",
    "pajangan_utama", "acara_cabang", "promo_any",
    "diskon_x_pajangan", "diskon_x_acara", "pajangan_x_acara", "avg4_x_diskon",
    # Calendar & entity group
    "horizon", "woy", "month", "day_of_month", "is_dec", "is_nov", "sin_woy", "cos_woy",
    "cabang_id", "produk_id", "kategori_id",
]

PROMO_PRICE_GROUP = [
    "harga_normal_rp", "diskon_persen", "harga_efektif", "harga_ratio_hist",
    "diskon_diff_hist", "hist_diskon12", "hist_harga12", "hist_pajangan12",
    "pajangan_utama", "acara_cabang", "promo_any",
    "diskon_x_pajangan", "diskon_x_acara", "pajangan_x_acara", "avg4_x_diskon",
]

FEATURE_COLS_NO_PROMO = [c for c in FEATURE_COLS_ALL if c not in PROMO_PRICE_GROUP]
CAT_COLS = ["cabang_id", "produk_id", "kategori_id"]


def assemble_dataset(target_df: pl.DataFrame, origin_df: pl.DataFrame, ly_df: pl.DataFrame) -> pl.DataFrame:
    df = target_df.join(origin_df, on=["cabang", "produk", "origin_idx"], how="left")
    df = df.join(ly_df, left_on=["cabang", "produk", "week_idx"], right_on=["cabang", "produk", "target_week_idx"], how="left")
    df = add_calendar_and_promo_features(df)
    # Fill seasonal lags for rare missing with avg12/0
    df = df.with_columns([
        pl.col("unit_ly").fill_null(pl.col("avg12")).fill_null(0.0),
        pl.col("unit_ly_ma3").fill_null(pl.col("avg12")).fill_null(0.0),
        pl.col("diskon_ly").fill_null(0.0),
        pl.col("pajangan_ly").fill_null(0.0),
    ])
    return df


def build_training_targets(hist_df: pl.DataFrame, origins: list[int]) -> pl.DataFrame:
    """Create multi-horizon target rows `(target_week = o + h)` for each origin `o` in `origins`."""
    parts = []
    max_w = int(hist_df["week_idx"].max())
    for h in [1, 2, 3, 4]:
        valid_targets = [o + h for o in origins if o + h <= max_w]
        part = hist_df.filter(pl.col("week_idx").is_in(valid_targets)).with_columns([
            pl.lit(h, dtype=pl.Int8).alias("horizon"),
            (pl.col("week_idx") - h).cast(pl.Int16).alias("origin_idx"),
        ])
        parts.append(part)
    return pl.concat(parts, how="vertical")


def run_task2(data_dir: str, out_dir: str, model_dir: str, sub_path: str):
    t_start = time.time()
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)

    print("=== TASK 2: RITEL FORECASTING ===")
    train_raw = pl.read_csv(os.path.join(data_dir, "train.csv"))
    val_raw = pl.read_csv(os.path.join(data_dir, "validation.csv"))
    test_raw = pl.read_csv(os.path.join(data_dir, "test.csv"))
    stok_raw = pl.read_csv(os.path.join(data_dir, "stok.csv"))

    # Data audit
    print(f"train rows: {len(train_raw):,} | val rows: {len(val_raw):,} | test rows: {len(test_raw):,}")
    print(f"train date range: {train_raw['awal_pekan'].min()} .. {train_raw['awal_pekan'].max()}")
    print(f"val   date range: {val_raw['awal_pekan'].min()} .. {val_raw['awal_pekan'].max()}")
    print(f"test  date range: {test_raw['awal_pekan'].min()} .. {test_raw['awal_pekan'].max()}")

    # Create deterministic nominal encodings from train (never use `id` or `stok.csv`)
    cabang_list = sorted(train_raw["cabang"].unique().to_list())
    produk_list = sorted(train_raw["produk"].unique().to_list())
    kat_list = sorted(train_raw["kategori"].unique().to_list())

    cabang_map = {k: i for i, k in enumerate(cabang_list)}
    produk_map = {k: i for i, k in enumerate(produk_list)}
    kat_map = {k: i for i, k in enumerate(kat_list)}

    all_dates = sorted(set(
        train_raw["awal_pekan"].unique().to_list()
        + val_raw["awal_pekan"].unique().to_list()
        + test_raw["awal_pekan"].unique().to_list()
    ))
    date_map = {d: i for i, d in enumerate(all_dates)}
    print(f"Total unique weeks: {len(all_dates)} (train={train_raw['awal_pekan'].n_unique()}, val={val_raw['awal_pekan'].n_unique()}, test={test_raw['awal_pekan'].n_unique()})")

    def prep(df: pl.DataFrame, has_unit=True) -> pl.DataFrame:
        cols = [
            pl.col("id"),
            pl.col("awal_pekan"),
            pl.col("awal_pekan").str.strptime(pl.Date, "%Y-%m-%d").alias("awal_pekan_dt"),
            pl.col("awal_pekan").replace_strict(date_map).cast(pl.Int16).alias("week_idx"),
            pl.col("cabang"),
            pl.col("produk"),
            pl.col("cabang").replace_strict(cabang_map).cast(pl.Int16).alias("cabang_id"),
            pl.col("produk").replace_strict(produk_map).cast(pl.Int16).alias("produk_id"),
            pl.col("kategori").replace_strict(kat_map).cast(pl.Int8).alias("kategori_id"),
            pl.col("harga_normal_rp").cast(pl.Float32),
            pl.col("diskon_persen").cast(pl.Float32),
            pl.col("pajangan_utama").cast(pl.Int8),
            pl.col("acara_cabang").cast(pl.Int8),
        ]
        if has_unit:
            cols.append(pl.col("unit").cast(pl.Float32))
        return df.select(cols)

    train_p = prep(train_raw, True)
    val_p = prep(val_raw, True)
    test_p = prep(test_raw, False)

    # Zero-sale stats & slow seller definition FROM TRAINING DATA ONLY
    zero_pct_train = float((train_p["unit"] == 0).mean() * 100.0)
    sku_stats = train_p.group_by(["cabang", "produk"]).agg([
        pl.col("unit").mean().alias("train_mean_unit"),
        (pl.col("unit") == 0).mean().alias("train_zero_rate"),
    ])
    slow_df = sku_stats.with_columns([
        ((pl.col("train_mean_unit") <= 1.0) | (pl.col("train_zero_rate") >= 0.5)).alias("is_slow_seller")
    ])
    n_slow = int(slow_df["is_slow_seller"].sum())
    print(f"Train zero-sale rows: {zero_pct_train:.2f}% | Slow sellers: {n_slow:,} / {len(slow_df):,} pairs")

    # 1. Build VALIDATION dataset strictly using cutoff Sunday 2024-11-03 (last train week idx = 147)
    train_max_w = int(train_p["week_idx"].max())  # 147
    print(f"Building origin features on train (up to week_idx={train_max_w}) ...")
    origin_tr = build_origin_features(train_p)
    ly_tr = build_seasonal_lag_table(train_p)

    # Select origins covering full annual cycle + dense recent months (every 3rd week in [52..120], every 2nd in [121..143])
    val_train_origins = list(range(52, 121, 3)) + list(range(122, train_max_w - 3, 2))
    print(f"Training origins ({len(val_train_origins)} origins x 4 horizons): {val_train_origins[0]}..{val_train_origins[-1]}")
    t_feat = time.time()
    tgt_tr = build_training_targets(train_p, val_train_origins)
    df_tr = assemble_dataset(tgt_tr, origin_tr, ly_tr)

    # Validation target: fixed origin_idx = train_max_w (147) for ALL 4 weeks (horizons 1..4)!
    val_tgt = val_p.with_columns([
        (pl.col("week_idx") - train_max_w).cast(pl.Int8).alias("horizon"),
        pl.lit(train_max_w, dtype=pl.Int16).alias("origin_idx"),
    ])
    df_val = assemble_dataset(val_tgt, origin_tr, ly_tr)
    print(f"Assembled train={len(df_tr):,} rows | val={len(df_val):,} rows in {time.time()-t_feat:.1f}s")

    # Verify zero leakage: origin_idx strictly < week_idx everywhere
    assert int((df_tr["origin_idx"] >= df_tr["week_idx"]).sum()) == 0
    assert int((df_val["origin_idx"] >= df_val["week_idx"]).sum()) == 0
    assert set(df_val["origin_idx"].unique().to_list()) == {train_max_w}
    assert sorted(df_val["horizon"].unique().to_list()) == [1, 2, 3, 4]
    print("Leakage check PASSED: all 4 validation weeks use single cutoff origin_idx =", train_max_w)

    # Convert to numpy/pandas once for fast GBDT training
    X_tr_all = df_tr.select(FEATURE_COLS_ALL).to_pandas()
    y_tr = df_tr["unit"].to_numpy().astype(np.float32)
    X_val_all = df_val.select(FEATURE_COLS_ALL).to_pandas()
    y_val = df_val["unit"].to_numpy().astype(np.float32)

    for c in CAT_COLS:
        X_tr_all[c] = X_tr_all[c].astype("category")
        X_val_all[c] = X_val_all[c].astype("category")

    results = []

    # Model 0: Baseline (average of last 4 known weeks, constant across all 4 horizons)
    pred_base = np.clip(df_val["avg4"].to_numpy().astype(np.float64), 0.0, None)
    m_base = compute_metrics(y_val, pred_base)
    results.append({"Model": "Baseline (Last-4-Weeks Avg)", "Features": "avg4 only", "Train_Time_s": 0.0, **m_base})
    print(f"[Baseline]      WAPE={m_base['WAPE']:.4f}% | MAE={m_base['MAE']:.4f} | RMSE={m_base['RMSE']:.4f} | Bias={m_base['Bias_pct']:+.2f}%")

    # Model 1: LightGBM (Tweedie - great for zero-inflated retail count data)
    lgb_params = dict(
        objective="tweedie",
        tweedie_variance_power=1.3,
        learning_rate=0.05,
        num_leaves=63,
        min_child_samples=80,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        n_estimators=700,
        random_state=SEED,
        n_jobs=-1,
        verbose=-1,
    )
    t0 = time.time()
    m_lgb = lgb.LGBMRegressor(**lgb_params)
    m_lgb.fit(
        X_tr_all, y_tr,
        eval_set=[(X_val_all, y_val)],
        eval_metric="l1",
        callbacks=[lgb.early_stopping(40, verbose=False)],
    )
    t_lgb = time.time() - t0
    pred_lgb = np.clip(m_lgb.predict(X_val_all), 0.0, None)
    res_lgb = compute_metrics(y_val, pred_lgb)
    results.append({
        "Model": f"LightGBM Tweedie (best_iter={m_lgb.best_iteration_})",
        "Features": f"All ({len(FEATURE_COLS_ALL)} features)",
        "Train_Time_s": round(t_lgb, 2),
        **res_lgb,
    })
    print(f"[LightGBM All]  WAPE={res_lgb['WAPE']:.4f}% | MAE={res_lgb['MAE']:.4f} | RMSE={res_lgb['RMSE']:.4f} | Bias={res_lgb['Bias_pct']:+.2f}% | {t_lgb:.1f}s")

    # Model 2: LightGBM L1/MAE? Let's test XGBoost Tweedie as second regressor family!
    xgb_tr = X_tr_all.copy()
    xgb_val = X_val_all.copy()
    for c in CAT_COLS:
        xgb_tr[c] = xgb_tr[c].cat.codes.astype(np.int32)
        xgb_val[c] = xgb_val[c].cat.codes.astype(np.int32)

    xgb_params = dict(
        objective="reg:tweedie",
        tweedie_variance_power=1.3,
        learning_rate=0.05,
        max_depth=7,
        min_child_weight=50,
        subsample=0.8,
        colsample_bytree=0.8,
        n_estimators=700,
        tree_method="hist",
        early_stopping_rounds=40,
        eval_metric="mae",
        random_state=SEED,
        n_jobs=-1,
    )
    t0 = time.time()
    m_xgb = xgb.XGBRegressor(**xgb_params)
    m_xgb.fit(xgb_tr, y_tr, eval_set=[(xgb_val, y_val)], verbose=False)
    t_xgb = time.time() - t0
    pred_xgb = np.clip(m_xgb.predict(xgb_val), 0.0, None)
    res_xgb = compute_metrics(y_val, pred_xgb)
    results.append({
        "Model": f"XGBoost Tweedie (best_iter={m_xgb.best_iteration})",
        "Features": f"All ({len(FEATURE_COLS_ALL)} features)",
        "Train_Time_s": round(t_xgb, 2),
        **res_xgb,
    })
    print(f"[XGBoost All]   WAPE={res_xgb['WAPE']:.4f}% | MAE={res_xgb['MAE']:.4f} | RMSE={res_xgb['RMSE']:.4f} | Bias={res_xgb['Bias_pct']:+.2f}% | {t_xgb:.1f}s")

    # Model 3: LightGBM Poisson (also great comparison!)
    t0 = time.time()
    m_lgb_pois = lgb.LGBMRegressor(
        objective="poisson",
        learning_rate=0.05,
        num_leaves=63,
        min_child_samples=80,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        n_estimators=700,
        random_state=SEED,
        n_jobs=-1,
        verbose=-1,
    )
    m_lgb_pois.fit(
        X_tr_all, y_tr,
        eval_set=[(X_val_all, y_val)],
        eval_metric="l1",
        callbacks=[lgb.early_stopping(40, verbose=False)],
    )
    t_pois = time.time() - t0
    pred_pois = np.clip(m_lgb_pois.predict(X_val_all), 0.0, None)
    res_pois = compute_metrics(y_val, pred_pois)
    results.append({
        "Model": f"LightGBM Poisson (best_iter={m_lgb_pois.best_iteration_})",
        "Features": f"All ({len(FEATURE_COLS_ALL)} features)",
        "Train_Time_s": round(t_pois, 2),
        **res_pois,
    })
    print(f"[LightGBM Pois] WAPE={res_pois['WAPE']:.4f}% | MAE={res_pois['MAE']:.4f} | RMSE={res_pois['RMSE']:.4f} | Bias={res_pois['Bias_pct']:+.2f}% | {t_pois:.1f}s")

    # Choose best validation model by primary metric WAPE
    candidates = [
        ("lgb_tweedie", res_lgb["WAPE"], pred_lgb, m_lgb.best_iteration_),
        ("xgb_tweedie", res_xgb["WAPE"], pred_xgb, m_xgb.best_iteration),
        ("lgb_poisson", res_pois["WAPE"], pred_pois, m_lgb_pois.best_iteration_),
    ]
    best_name, best_wape, best_val_pred, best_iter = sorted(candidates, key=lambda x: x[1])[0]
    print(f"\n>>> BEST MODEL on validation (WAPE): {best_name} ({best_wape:.4f}%)")

    # Feature group ablation: remove PROMO_PRICE_GROUP and refit LightGBM Tweedie
    t0 = time.time()
    X_tr_np = X_tr_all[FEATURE_COLS_NO_PROMO]
    X_val_np = X_val_all[FEATURE_COLS_NO_PROMO]
    m_abl = lgb.LGBMRegressor(**lgb_params)
    m_abl.fit(
        X_tr_np, y_tr,
        eval_set=[(X_val_np, y_val)],
        eval_metric="l1",
        callbacks=[lgb.early_stopping(40, verbose=False)],
    )
    t_abl = time.time() - t0
    pred_abl = np.clip(m_abl.predict(X_val_np), 0.0, None)
    res_abl = compute_metrics(y_val, pred_abl)
    results.append({
        "Model": f"LightGBM Tweedie (NO Promo/Price, iter={m_abl.best_iteration_})",
        "Features": f"Without Promo/Price ({len(FEATURE_COLS_NO_PROMO)} features)",
        "Train_Time_s": round(t_abl, 2),
        **res_abl,
    })
    print(f"[Ablation NoPromo] WAPE={res_abl['WAPE']:.4f}% (delta={res_abl['WAPE']-res_lgb['WAPE']:+.4f} pp) | MAE={res_abl['MAE']:.4f} | RMSE={res_abl['RMSE']:.4f}")

    # Blend check (LightGBM + XGBoost 50/50)
    pred_blend = 0.5 * pred_lgb + 0.5 * pred_xgb
    res_blend = compute_metrics(y_val, pred_blend)
    results.append({
        "Model": "Blend (50% LGB Tweedie + 50% XGB Tweedie)",
        "Features": f"All ({len(FEATURE_COLS_ALL)} features)",
        "Train_Time_s": round(t_lgb + t_xgb, 2),
        **res_blend,
    })
    print(f"[Blend 50/50]   WAPE={res_blend['WAPE']:.4f}% | MAE={res_blend['MAE']:.4f} | RMSE={res_blend['RMSE']:.4f}")
    if res_blend["WAPE"] < best_wape:
        print(">>> Blend outperforms single models! Using Blend for final test forecast.")
        use_blend = True
        best_val_pred = pred_blend
        best_final_name = "Blend (50% LightGBM Tweedie + 50% XGBoost Tweedie)"
    else:
        use_blend = False
        best_final_name = best_name

    # Error analysis on validation set
    val_eval = df_val.select(["id", "awal_pekan", "cabang", "produk", "horizon", "diskon_persen", "pajangan_utama", "acara_cabang", "unit"]).join(
        slow_df.select(["cabang", "produk", "is_slow_seller", "train_mean_unit", "train_zero_rate"]),
        on=["cabang", "produk"],
        how="left",
    ).to_pandas()
    val_eval["pred"] = best_val_pred
    val_eval["pred_base"] = pred_base
    val_eval["abs_err"] = np.abs(val_eval["unit"] - val_eval["pred"])
    val_eval["sq_err"] = (val_eval["unit"] - val_eval["pred"]) ** 2
    val_eval["is_promo"] = (val_eval["diskon_persen"] > 0) | (val_eval["pajangan_utama"] > 0) | (val_eval["acara_cabang"] > 0)

    # Breakdown metrics
    err_breakdown = {}
    for grp_name, mask in [
        ("Slow Sellers", val_eval["is_slow_seller"] == True),
        ("Regular Sellers", val_eval["is_slow_seller"] == False),
        ("Promo Weeks", val_eval["is_promo"] == True),
        ("Non-Promo Weeks", val_eval["is_promo"] == False),
        ("Zero-Sale Actual", val_eval["unit"] == 0),
        ("Non-Zero Actual", val_eval["unit"] > 0),
    ]:
        sub = val_eval[mask]
        err_breakdown[grp_name] = {
            "n_rows": int(len(sub)),
            **compute_metrics(sub["unit"], sub["pred"]),
            "Baseline_WAPE": compute_metrics(sub["unit"], sub["pred_base"])["WAPE"],
        }

    # Horizon breakdown
    horizon_breakdown = {}
    for h in [1, 2, 3, 4]:
        sub = val_eval[val_eval["horizon"] == h]
        horizon_breakdown[f"Week+{h}"] = {
            **compute_metrics(sub["unit"], sub["pred"]),
            "Baseline_WAPE": compute_metrics(sub["unit"], sub["pred_base"])["WAPE"],
        }

    # Largest single miss impact
    worst_idx = val_eval["abs_err"].idxmax()
    worst_row = val_eval.loc[worst_idx]
    no_worst = val_eval.drop(index=worst_idx)
    m_with = compute_metrics(val_eval["unit"], val_eval["pred"])
    m_without = compute_metrics(no_worst["unit"], no_worst["pred"])
    large_miss_info = {
        "id": str(worst_row["id"]),
        "awal_pekan": str(worst_row["awal_pekan"]),
        "cabang": str(worst_row["cabang"]),
        "produk": str(worst_row["produk"]),
        "horizon": int(worst_row["horizon"]),
        "diskon_persen": float(worst_row["diskon_persen"]),
        "pajangan_utama": int(worst_row["pajangan_utama"]),
        "acara_cabang": int(worst_row["acara_cabang"]),
        "actual_unit": float(worst_row["unit"]),
        "pred_unit": round(float(worst_row["pred"]), 2),
        "abs_err": round(float(worst_row["abs_err"]), 2),
        "RMSE_with_miss": m_with["RMSE"],
        "RMSE_without_miss": m_without["RMSE"],
        "RMSE_delta_from_1_row": round(m_with["RMSE"] - m_without["RMSE"], 4),
        "MAE_with_miss": m_with["MAE"],
        "MAE_without_miss": m_without["MAE"],
        "WAPE_with_miss": m_with["WAPE"],
        "WAPE_without_miss": m_without["WAPE"],
    }
    print(f"Largest miss: {large_miss_info['cabang']}/{large_miss_info['produk']} on {large_miss_info['awal_pekan']} | actual={large_miss_info['actual_unit']:.0f}, pred={large_miss_info['pred_unit']:.1f}, RMSE delta={large_miss_info['RMSE_delta_from_1_row']:+.4f}")

    # 2. REFIT ON FULL HISTORY (TRAIN + VALIDATION through Sunday 2024-12-01) -> PREDICT TEST
    full_hist = pl.concat([train_p, val_p], how="vertical")
    full_max_w = int(full_hist["week_idx"].max())  # 151 (2024-11-25)
    print(f"\nRefitting on train+validation (up to week_idx={full_max_w}, 2024-11-25) ...")
    origin_full = build_origin_features(full_hist)
    ly_full = build_seasonal_lag_table(full_hist)

    # Same density, shifted +4 weeks to include validation weeks in training
    refit_origins = list(range(56, 125, 3)) + list(range(126, full_max_w - 3, 2))
    tgt_full = build_training_targets(full_hist, refit_origins)
    df_full = assemble_dataset(tgt_full, origin_full, ly_full)

    test_tgt = test_p.with_columns([
        (pl.col("week_idx") - full_max_w).cast(pl.Int8).alias("horizon"),
        pl.lit(full_max_w, dtype=pl.Int16).alias("origin_idx"),
    ])
    df_test = assemble_dataset(test_tgt, origin_full, ly_full)

    assert set(df_test["origin_idx"].unique().to_list()) == {full_max_w}
    assert sorted(df_test["horizon"].unique().to_list()) == [1, 2, 3, 4]

    X_full = df_full.select(FEATURE_COLS_ALL).to_pandas()
    y_full = df_full["unit"].to_numpy().astype(np.float32)
    X_test = df_test.select(FEATURE_COLS_ALL).to_pandas()
    for c in CAT_COLS:
        X_full[c] = X_full[c].astype("category")
        X_test[c] = X_test[c].astype("category")

    t0 = time.time()
    n_lgb = max(50, int(m_lgb.best_iteration_))
    lgb_refit_params = {**lgb_params, "n_estimators": n_lgb}
    m_lgb_full = lgb.LGBMRegressor(**lgb_refit_params)
    m_lgb_full.fit(X_full, y_full)
    test_pred_lgb = np.clip(m_lgb_full.predict(X_test), 0.0, None)
    m_lgb_full.booster_.save_model(os.path.join(model_dir, "task2_lgb_tweedie.txt"))

    if use_blend or best_name == "xgb_tweedie":
        xgb_full = X_full.copy()
        xgb_test = X_test.copy()
        for c in CAT_COLS:
            xgb_full[c] = xgb_full[c].cat.codes.astype(np.int32)
            xgb_test[c] = xgb_test[c].cat.codes.astype(np.int32)
        n_xgb = max(50, int(m_xgb.best_iteration))
        xgb_refit_params = {k: v for k, v in xgb_params.items() if k != "early_stopping_rounds"}
        xgb_refit_params["n_estimators"] = n_xgb
        m_xgb_full = xgb.XGBRegressor(**xgb_refit_params)
        m_xgb_full.fit(xgb_full, y_full, verbose=False)
        test_pred_xgb = np.clip(m_xgb_full.predict(xgb_test), 0.0, None)
        m_xgb_full.save_model(os.path.join(model_dir, "task2_xgb_tweedie.json"))
        final_test_pred = 0.5 * test_pred_lgb + 0.5 * test_pred_xgb if use_blend else test_pred_xgb
    elif best_name == "lgb_poisson":
        m_pois_full = lgb.LGBMRegressor(
            objective="poisson", learning_rate=0.05, num_leaves=63, min_child_samples=80,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            n_estimators=max(50, int(m_lgb_pois.best_iteration_)),
            random_state=SEED, n_jobs=-1, verbose=-1,
        )
        m_pois_full.fit(X_full, y_full)
        final_test_pred = np.clip(m_pois_full.predict(X_test), 0.0, None)
        m_pois_full.booster_.save_model(os.path.join(model_dir, "task2_lgb_poisson.txt"))
    else:
        final_test_pred = test_pred_lgb

    t_refit = time.time() - t0
    print(f"Refit + test prediction completed in {t_refit:.1f}s")

    # Save submission matching sample_submission.csv order & IDs
    sub_df = pd.DataFrame({
        "id": df_test["id"].to_list(),
        "unit": np.round(final_test_pred, 4),
    })
    tmpl = pd.read_csv(os.path.join(data_dir, "sample_submission.csv"), usecols=["id"])
    sub_df = tmpl.merge(sub_df, on="id", how="left")
    assert sub_df["unit"].isna().sum() == 0
    assert (sub_df["unit"] < 0).sum() == 0
    sub_df.to_csv(sub_path, index=False, float_format="%.4f")
    print(f"Saved {sub_path}: {len(sub_df):,} rows | total forecast units={sub_df['unit'].sum():,.1f}")

    # 3. OPTIONAL RESTOCK EXERCISE (using stok.csv ONLY AFTER prediction is done!)
    fc_4w = df_test.select(["cabang", "produk"]).with_columns(
        pl.Series("fc_unit", final_test_pred)
    ).group_by(["cabang", "produk"]).agg(
        pl.col("fc_unit").sum().alias("fc_4w")
    )
    stok_eval = stok_raw.join(fc_4w, on=["cabang", "produk"], how="left").to_pandas()
    # Estimate 4-week residual std per SKU from validation
    val_4w = val_eval.groupby(["cabang", "produk"], as_index=False).agg(
        act_4w=("unit", "sum"),
        pred_4w=("pred", "sum"),
    )
    val_4w["err_4w"] = val_4w["act_4w"] - val_4w["pred_4w"]
    global_rel_std = float((val_4w["err_4w"] / np.maximum(val_4w["pred_4w"], 1.0)).clip(-1, 3).std())
    # Critical fractile: Cu / (Cu + Co) = 4000 / (4000 + 1000) = 0.80 -> z = 0.8416
    z_opt = 0.8416

    def calc_order_units(forecast, stock, pack, safety=0.0):
        need = np.maximum(0.0, forecast + safety - stock)
        return np.ceil(need / pack) * pack

    order_no_ss = calc_order_units(stok_eval["fc_4w"].values, stok_eval["stok_awal"].values, stok_eval["isi_karton"].values, 0.0)
    safety_vec = z_opt * np.maximum(1.0, stok_eval["fc_4w"].values * 0.25)
    order_with_ss = calc_order_units(stok_eval["fc_4w"].values, stok_eval["stok_awal"].values, stok_eval["isi_karton"].values, safety_vec)

    # Evaluate both policies on validation 4w demand residuals (demand scenarios: -20%, 0%, +20%, +empirical err)
    scenarios = {}
    base_d = val_4w["pred_4w"].values
    for s_name, actual_d in [
        ("Permintaan = -15% dari prediksi", np.maximum(0, base_d * 0.85)),
        ("Permintaan = Sesuai prediksi", np.maximum(0, base_d)),
        ("Permintaan = +15% dari prediksi", np.maximum(0, base_d * 1.15)),
        ("Aktual Validasi (Empiris Nov 2024)", val_4w["act_4w"].values),
    ]:
        cost_no_ss = np.maximum(0, base_d - actual_d).sum() * 1000 + np.maximum(0, actual_d - base_d).sum() * 4000
        ss_v = z_opt * np.maximum(1.0, base_d * 0.25)
        cost_ss = np.maximum(0, base_d + ss_v - actual_d).sum() * 1000 + np.maximum(0, actual_d - (base_d + ss_v)).sum() * 4000
        scenarios[s_name] = {
            "Cost_NoSafety_Rp": round(float(cost_no_ss), 0),
            "Cost_WithSafety_Rp": round(float(cost_ss), 0),
            "Saving_Rp": round(float(cost_no_ss - cost_ss), 0),
        }

    restock_summary = {
        "total_order_no_safety_units": int(order_no_ss.sum()),
        "total_order_with_safety_units": int(order_with_ss.sum()),
        "z_critical_fractile_80pct": z_opt,
        "global_rel_std_val": round(global_rel_std, 4),
        "scenarios": scenarios,
    }

    # Feature importance plot (top 15 from LightGBM)
    fi = pd.Series(m_lgb.feature_importances_, index=FEATURE_COLS_ALL).sort_values(ascending=True).tail(15)
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    fi.plot(kind="barh", color="#2a9d8f", ax=ax)
    ax.set_title("Task 2 (Ritel): 15 Fitur Terpenting - LightGBM Tweedie")
    ax.set_xlabel("Split Importance")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "task2_feature_importance.png"), dpi=160)
    plt.close()

    # Model comparison bar chart
    df_res = pd.DataFrame(results)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    short_labels = ["Baseline\n(Avg 4W)", "LGB Tweedie\n(All)", "XGB Tweedie\n(All)", "LGB Poisson\n(All)", "LGB Tweedie\n(No Promo)", "Blend\n(LGB+XGB)"]
    colors = ["#6c757d", "#2a9d8f", "#457b9d", "#e9c46a", "#e76f51", "#1d3557"]
    axes[0].bar(short_labels, df_res["WAPE"], color=colors)
    axes[0].set_title("Perbandingan WAPE Validasi (%) - Lebih Rendah Lebih Baik")
    axes[0].set_ylabel("WAPE (%)")
    for i, v in enumerate(df_res["WAPE"]):
        axes[0].text(i, v + 0.3, f"{v:.2f}%", ha="center", fontsize=8)
    axes[0].tick_params(axis="x", labelsize=8)

    # Horizon WAPE: Baseline vs Best Model
    hs = [1, 2, 3, 4]
    b_w = [horizon_breakdown[f"Week+{h}"]["Baseline_WAPE"] for h in hs]
    m_w = [horizon_breakdown[f"Week+{h}"]["WAPE"] for h in hs]
    x = np.arange(len(hs))
    w = 0.35
    axes[1].bar(x - w/2, b_w, w, label="Baseline (Avg 4W)", color="#adb5bd")
    axes[1].bar(x + w/2, m_w, w, label=best_final_name[:22], color="#2a9d8f")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([f"Pekan +{h}" for h in hs])
    axes[1].set_ylabel("WAPE (%)")
    axes[1].set_title("WAPE Validasi per Horizon Prediksi")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "task2_model_comparison.png"), dpi=160)
    plt.close()

    # Error breakdown & daily/weekly forecast plot
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    groups = ["Slow Sellers", "Regular Sellers", "Promo Weeks", "Non-Promo Weeks"]
    g_base = [err_breakdown[g]["Baseline_WAPE"] for g in groups]
    g_best = [err_breakdown[g]["WAPE"] for g in groups]
    xg = np.arange(len(groups))
    axes[0].bar(xg - 0.18, g_base, 0.36, label="Baseline", color="#adb5bd")
    axes[0].bar(xg + 0.18, g_best, 0.36, label="Model Terbaik", color="#457b9d")
    axes[0].set_xticks(xg)
    axes[0].set_xticklabels(groups, fontsize=8.5, rotation=10)
    axes[0].set_ylabel("WAPE (%)")
    axes[0].set_title("WAPE Validasi: Slow Sellers & Pekan Promo")
    axes[0].legend()

    wk_act = val_eval.groupby("awal_pekan")["unit"].sum()
    wk_pred = val_eval.groupby("awal_pekan")["pred"].sum()
    fc_wk = df_test.select(["awal_pekan"]).with_columns(pl.Series("pred", final_test_pred)).group_by("awal_pekan").agg(pl.col("pred").sum()).sort("awal_pekan").to_pandas()
    all_x = list(wk_act.index) + list(fc_wk["awal_pekan"])
    axes[1].plot(range(len(wk_act)), wk_act.values, "o-", label="Aktual Validasi (Nov)", color="#1d3557", linewidth=2)
    axes[1].plot(range(len(wk_pred)), wk_pred.values, "s--", label="Prediksi Validasi (Nov)", color="#2a9d8f", linewidth=2)
    axes[1].plot(range(len(wk_act), len(all_x)), fc_wk["pred"].values, "^-", label="Forecast Uji (Des)", color="#e76f51", linewidth=2)
    axes[1].set_xticks(range(len(all_x)))
    axes[1].set_xticklabels([d[5:] for d in all_x], rotation=30, fontsize=8)
    axes[1].set_ylabel("Total Unit (32 cabang x 1.000 SKU)")
    axes[1].set_title("Total Penjualan Mingguan: Validasi & Forecast Des")
    axes[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "task2_error_and_forecast.png"), dpi=160)
    plt.close()

    summary = {
        "hardware": f"{platform.processor()} ({os.cpu_count()} threads)",
        "seed": SEED,
        "train_rows": int(len(train_raw)),
        "val_rows": int(len(val_raw)),
        "test_rows": int(len(test_raw)),
        "train_zero_sale_pct": round(zero_pct_train, 2),
        "slow_sellers_count": n_slow,
        "total_series": int(len(slow_df)),
        "train_origins_count": len(val_train_origins),
        "assembled_train_rows": int(len(df_tr)),
        "best_model": best_final_name,
        "models": results,
        "ablation_delta_wape_pp": round(res_abl["WAPE"] - res_lgb["WAPE"], 4),
        "ablation_delta_mae": round(res_abl["MAE"] - res_lgb["MAE"], 4),
        "horizon_breakdown": horizon_breakdown,
        "error_breakdown": err_breakdown,
        "largest_miss": large_miss_info,
        "refit_time_s": round(t_refit, 2),
        "test_total_forecast_units": round(float(final_test_pred.sum()), 2),
        "test_weekly_forecast": {str(r["awal_pekan"]): round(float(r["pred"]), 1) for _, r in fc_wk.iterrows()},
        "restock_exercise": restock_summary,
        "total_runtime_s": round(time.time() - t_start, 2),
    }
    with open(os.path.join(out_dir, "task2_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\nTask 2 DONE in {summary['total_runtime_s']:.1f}s!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=r"C:\Users\ASUS\.gemini\antigravity\scratch\uas_ml_data\ritel")
    parser.add_argument("--out-dir", default=r"C:\Users\ASUS\.gemini\antigravity\scratch\uas-ml\code\outputs")
    parser.add_argument("--model-dir", default=r"C:\Users\ASUS\.gemini\antigravity\scratch\uas-ml\code\models")
    parser.add_argument("--sub-path", default=r"C:\Users\ASUS\.gemini\antigravity\scratch\uas-ml\prediksi_regresi.csv")
    args = parser.parse_args()
    run_task2(args.data_dir, args.out_dir, args.model_dir, args.sub_path)
