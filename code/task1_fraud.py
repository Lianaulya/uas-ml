"""Task 1: Deteksi Fraud pada Pembayaran Digital (5 Juta Transaksi, 512 Fitur).

Memory-safe out-of-core pipeline using DuckDB + PyArrow + LightGBM + XGBoost + SGDClassifier:
- Train     : days 1-160   (part-001..016, 4,000,000 rows, original fraud rate)
- Validation: days 161-180 (part-017..018,   500,000 rows, original fraud rate, UNTOUCHED)
- Test      : days 181-200 (part-019..020,   500,000 rows, labels hidden)

Key design:
1. Audits fraud rates across train & validation, plus missing (-1) rates in signal_01..signal_16.
2. Replaces -1 with NaN in signal_01..signal_16 (preserving native missing-value routing in GBDTs)
   and adds explicit missingness indicator count (`n_missing_signals`).
3. Compares feature sets on the EXACT SAME 500,000 validation rows:
   - Base (80 transaction/profile/telemetry features) on full 4M train rows (SGD linear + LightGBM)
   - Full 512 features (Base + 432 History) on controlled train sample (ALL positives + 360k negatives,
     log-odds offset recalibrated!) to evaluate wider feature set & select Top-80 features from TRAIN ONLY.
   - Selected Top-80 features + domain velocity ratios on FULL 4M train rows: LightGBM vs XGBoost vs Blend.
   - Also tests resampling vs original fraud rate on train only (validation stays original!).
4. Simulates exact daily review queue (top 250 highest probabilities/day, tie-break smaller event_id).
5. Extracts 1 False Alarm (FP inside top-250) and 1 Missed Case (FN outside top-250) for error analysis.
6. Refits winning config on train + validation (4.5M rows) and writes prediksi_klasifikasi.csv.
"""

import argparse
import gc
import json
import math
import os
import platform
import time
import warnings

import duckdb
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import xgboost as xgb
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

SEED = 42
np.random.seed(SEED)
DAILY_CAPACITY = 250


def logit(p):
    p = np.clip(p, 1e-7, 1.0 - 1e-7)
    return np.log(p / (1.0 - p))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def recalibrate_sampled_prob(p_sampled: np.ndarray, neg_keep_ratio: float) -> np.ndarray:
    """Adjust probabilities from negative-downsampled training back to original base rate."""
    if neg_keep_ratio >= 1.0:
        return np.clip(p_sampled, 1e-7, 1.0 - 1e-7)
    return sigmoid(logit(p_sampled) + math.log(neg_keep_ratio))


def simulate_daily_queue(df_meta: pd.DataFrame, probs: np.ndarray, k: int = DAILY_CAPACITY):
    """Exact daily queue simulation: top `k` scores/day, tie-break by smaller event_id."""
    tmp = pd.DataFrame({
        "event_id": df_meta["event_id"].to_numpy(),
        "day": df_meta["day"].to_numpy(),
        "is_fraud": df_meta["is_fraud"].to_numpy(dtype=np.int8),
        "prob": np.asarray(probs, dtype=np.float64),
    })
    # Sort descending by prob, ascending by event_id for deterministic tie-break
    tmp.sort_values(["day", "prob", "event_id"], ascending=[True, False, True], inplace=True)
    tmp["rank_day"] = tmp.groupby("day").cumcount()
    selected = tmp[tmp["rank_day"] < k]
    missed = tmp[(tmp["rank_day"] >= k) & (tmp["is_fraud"] == 1)]

    tp = int(selected["is_fraud"].sum())
    fp = int(len(selected) - tp)
    total_fraud = int(tmp["is_fraud"].sum())
    fn = total_fraud - tp
    n_reviewed = int(len(selected))

    prec_k = tp / n_reviewed if n_reviewed > 0 else 0.0
    rec_k = tp / total_fraud if total_fraud > 0 else 0.0
    daily_stats = tmp.assign(sel=(tmp["rank_day"] < k).astype(int)).groupby("day").agg(
        total_fraud=("is_fraud", "sum"),
        caught=("is_fraud", lambda s: int(s.iloc[:k].sum())),
        min_sel_prob=("prob", lambda s: float(s.iloc[k - 1]) if len(s) >= k else float(s.iloc[-1])),
    ).reset_index()

    return {
        "n_days": int(tmp["day"].nunique()),
        "total_reviewed": n_reviewed,
        "total_fraud": total_fraud,
        "TP_caught": tp,
        "FP_false_alarms": fp,
        "FN_missed": fn,
        "precision_at_250": round(prec_k, 4),
        "recall_at_250": round(rec_k, 4),
        "lift_vs_random": round(prec_k / (total_fraud / len(tmp)), 2),
        "daily_stats": daily_stats,
        "false_alarms_df": selected[selected["is_fraud"] == 0],
        "missed_df": missed,
    }


def evaluate_all_metrics(df_meta: pd.DataFrame, probs: np.ndarray, k: int = DAILY_CAPACITY):
    y = df_meta["is_fraud"].to_numpy(dtype=np.int8)
    probs = np.clip(np.asarray(probs, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    pr_auc = float(average_precision_score(y, probs))
    roc_auc = float(roc_auc_score(y, probs))
    ll = float(log_loss(y, probs))
    q = simulate_daily_queue(df_meta, probs, k=k)
    return {
        "PR_AUC": round(pr_auc, 4),
        "ROC_AUC": round(roc_auc, 4),
        "LogLoss": round(ll, 5),
        "Precision_250": q["precision_at_250"],
        "Recall_250": q["recall_at_250"],
        "TP_caught": q["TP_caught"],
        "FP_false_alarms": q["FP_false_alarms"],
        "FN_missed": q["FN_missed"],
        "Lift_250": q["lift_vs_random"],
    }, q


def load_parquet_cols(file_list: list[str], cols: list[str], signal_cols: list[str]) -> np.ndarray:
    """Memory-efficient float32 loader converting -1 in signal_01..16 to NaN."""
    total_rows = sum(pq.read_metadata(f).num_rows for f in file_list)
    mat = np.empty((total_rows, len(cols)), dtype=np.float32)
    sig_set = set(signal_cols)
    sig_idxs = [i for i, c in enumerate(cols) if c in sig_set]

    offset = 0
    for f in file_list:
        tbl = pq.read_table(f, columns=cols)
        n = tbl.num_rows
        for j, c in enumerate(cols):
            arr = tbl.column(c).to_numpy(zero_copy_only=False).astype(np.float32, copy=False)
            mat[offset:offset + n, j] = arr
        offset += n
        del tbl

    for j in sig_idxs:
        col_view = mat[:, j]
        col_view[col_view == -1.0] = np.nan
    return mat


def add_domain_features(mat: np.ndarray, col_names: list[str], signal_cols: list[str]):
    """Add zero-leakage transaction-time ratio & missingness features."""
    idx = {c: i for i, c in enumerate(col_names)}
    extras = []
    extra_names = []

    def get(name):
        return mat[:, idx[name]] if name in idx else None

    # 1. Missing signal count
    present_sigs = [idx[c] for c in signal_cols if c in idx]
    if present_sigs:
        n_miss = np.isnan(mat[:, present_sigs]).sum(axis=1).astype(np.float32)
        extras.append(n_miss)
        extra_names.append("n_missing_signals")

    # 2. Monetary ratios
    amt = get("amount_rp")
    for ref_col, nm in [
        ("reference_amount_rp", "amt_over_ref"),
        ("limit_rp", "amt_over_limit"),
        ("basket_ref_rp", "amt_over_basket"),
    ]:
        ref = get(ref_col)
        if amt is not None and ref is not None:
            extras.append((amt / (np.maximum(ref, 0.0) + 1.0)).astype(np.float32))
            extra_names.append(nm)

    fee = get("service_fee_rp")
    if amt is not None and fee is not None:
        extras.append((fee / (np.maximum(amt, 0.0) + 1.0)).astype(np.float32))
        extra_names.append("fee_ratio")

    # 3. Velocity spikes (1d vs 30d daily average)
    for pref in ["acct", "shop", "dev"]:
        c1, c30 = get(f"{pref}_1d_txn"), get(f"{pref}_30d_txn")
        if c1 is not None and c30 is not None:
            extras.append((c1 / (c30 / 30.0 + 0.1)).astype(np.float32))
            extra_names.append(f"{pref}_velocity_1d_30d")
        c3, c14 = get(f"{pref}_3d_txn"), get(f"{pref}_14d_txn")
        if c3 is not None and c14 is not None:
            extras.append((c3 / (c14 * 3.0 / 14.0 + 0.1)).astype(np.float32))
            extra_names.append(f"{pref}_velocity_3d_14d")

    if amt is not None:
        a_val = get("acct_30d_value_k")
        a_cnt = get("acct_30d_txn")
        if a_val is not None and a_cnt is not None:
            mean_val = (a_val * 1000.0) / (a_cnt + 1.0)
            extras.append((amt / (np.maximum(mean_val, 0.0) + 1000.0)).astype(np.float32))
            extra_names.append("amt_over_acct30_mean")

    if extras:
        return np.column_stack([mat] + extras).astype(np.float32, copy=False), col_names + extra_names
    return mat, col_names


def load_meta(file_list: list[str], has_label: bool = True) -> pd.DataFrame:
    cols = ["event_id", "day", "second"] + (["is_fraud"] if has_label else [])
    parts = [pq.read_table(f, columns=cols).to_pandas() for f in file_list]
    return pd.concat(parts, ignore_index=True)


def run_task1(data_dir: str, out_dir: str, model_dir: str, sub_path: str):
    t_start = time.time()
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)

    train_files = sorted(os.path.join(data_dir, "train", f) for f in os.listdir(os.path.join(data_dir, "train")) if f.endswith(".parquet"))
    val_files = sorted(os.path.join(data_dir, "validation", f) for f in os.listdir(os.path.join(data_dir, "validation")) if f.endswith(".parquet"))
    test_files = sorted(os.path.join(data_dir, "test", f) for f in os.listdir(os.path.join(data_dir, "test")) if f.endswith(".parquet"))

    fitur_df = pd.read_csv(os.path.join(data_dir, "fitur.csv"))
    all_512_cols = fitur_df["feature"].tolist()
    base_80_cols = fitur_df.iloc[:80]["feature"].tolist()
    signal_cols = [f"signal_{i:02d}" for i in range(1, 17)]
    assert len(all_512_cols) == 512 and len(base_80_cols) == 80

    print("=== TASK 1: DIGITAL PAYMENT FRAUD DETECTION ===")
    con = duckdb.connect()
    d = data_dir.replace("\\", "/")

    # 1. Data audit: fraud rates & missing (-1) rates
    tr_n, tr_pos = con.execute(f"SELECT COUNT(*), SUM(is_fraud) FROM read_parquet('{d}/train/*.parquet')").fetchone()
    va_n, va_pos = con.execute(f"SELECT COUNT(*), SUM(is_fraud) FROM read_parquet('{d}/validation/*.parquet')").fetchone()
    te_n = con.execute(f"SELECT COUNT(*) FROM read_parquet('{d}/test/*.parquet')").fetchone()[0]
    tr_rate = float(tr_pos / tr_n)
    va_rate = float(va_pos / va_n)

    sig_expr = ", ".join([f"AVG(CASE WHEN {c} = -1 THEN 1.0 ELSE 0.0 END)" for c in signal_cols])
    sig_miss_tr = con.execute(f"SELECT {sig_expr} FROM read_parquet('{d}/train/*.parquet')").fetchone()
    sig_miss_va = con.execute(f"SELECT {sig_expr} FROM read_parquet('{d}/validation/*.parquet')").fetchone()
    signal_audit = {
        c: {"train_pct": round(r1 * 100, 2), "val_pct": round(r2 * 100, 2)}
        for c, r1, r2 in zip(signal_cols, sig_miss_tr, sig_miss_va)
    }

    # Check ID uniqueness on validation & test
    dup_val = con.execute(f"SELECT COUNT(*) - COUNT(DISTINCT event_id) FROM read_parquet('{d}/validation/*.parquet')").fetchone()[0]
    dup_test = con.execute(f"SELECT COUNT(*) - COUNT(DISTINCT event_id) FROM read_parquet('{d}/test/*.parquet')").fetchone()[0]
    print(f"Train: {tr_n:,} rows, {int(tr_pos):,} fraud ({tr_rate*100:.4f}%)")
    print(f"Val  : {va_n:,} rows, {int(va_pos):,} fraud ({va_rate*100:.4f}%) | avg/day={va_pos/20:.1f} vs 250 capacity")
    print(f"Test : {te_n:,} rows | dup_val={dup_val}, dup_test={dup_test}")

    val_meta = load_meta(val_files, has_label=True)
    y_val = val_meta["is_fraud"].to_numpy(dtype=np.int8)
    train_meta = load_meta(train_files, has_label=True)
    y_train = train_meta["is_fraud"].to_numpy(dtype=np.int8)

    results = []

    # ------------------------------------------------------------------
    # EXPERIMENT A: BASE 80 FEATURES (FULL 4M TRAIN) - Linear SGD & LightGBM
    # ------------------------------------------------------------------
    print("\n[Exp A] Loading Base 80 features (4M train + 500k val) ...")
    X_tr_base = load_parquet_cols(train_files, base_80_cols, signal_cols)
    X_va_base = load_parquet_cols(val_files, base_80_cols, signal_cols)
    mem_base_gb = X_tr_base.nbytes / (1024 ** 3)

    # A1: Incremental Linear Baseline (SGDClassifier log_loss) on Base 80
    t0 = time.time()
    sc_base = StandardScaler()
    # Fit scaler on 200k train sample (zero leakage, fast)
    rng = np.random.default_rng(SEED)
    sc_idx = rng.choice(len(y_train), size=200000, replace=False)
    sample_sc = X_tr_base[sc_idx].copy()
    col_med = np.nanmedian(sample_sc, axis=0)
    col_med = np.where(np.isnan(col_med), 0.0, col_med)
    inds = np.where(np.isnan(sample_sc))
    sample_sc[inds] = np.take(col_med, inds[1])
    sc_base.fit(sample_sc)
    del sample_sc

    sgd = SGDClassifier(loss="log_loss", alpha=1e-4, max_iter=1, random_state=SEED)
    bs = 250000
    for start in range(0, len(y_train), bs):
        xb = X_tr_base[start:start + bs].copy()
        inds = np.where(np.isnan(xb))
        if len(inds[0]) > 0:
            xb[inds] = np.take(col_med, inds[1])
        xb = np.clip(sc_base.transform(xb), -8.0, 8.0)
        sgd.partial_fit(xb, y_train[start:start + bs], classes=np.array([0, 1]))
    # Score val
    xv_sgd = X_va_base.copy()
    inds = np.where(np.isnan(xv_sgd))
    if len(inds[0]) > 0:
        xv_sgd[inds] = np.take(col_med, inds[1])
    prob_sgd = sgd.predict_proba(np.clip(sc_base.transform(xv_sgd), -8.0, 8.0))[:, 1]
    t_sgd = time.time() - t0
    m_sgd, _ = evaluate_all_metrics(val_meta, prob_sgd)
    results.append({"Model": "SGD Logistic (Base 80, incremental)", "Features": 80, "Train_Rows": tr_n, "Time_s": round(t_sgd, 1), "Mem_GB": round(mem_base_gb, 2), **m_sgd})
    print(f"  SGD Base 80  -> PR-AUC={m_sgd['PR_AUC']:.4f} | ROC-AUC={m_sgd['ROC_AUC']:.4f} | P@250={m_sgd['Precision_250']:.4f} | R@250={m_sgd['Recall_250']:.4f} | {t_sgd:.1f}s")
    del xv_sgd

    # A2: LightGBM on Base 80 (FULL 4M rows)
    t0 = time.time()
    dtr_base = lgb.Dataset(X_tr_base, label=y_train, feature_name=base_80_cols, free_raw_data=True)
    dva_base = lgb.Dataset(X_va_base, label=y_val, feature_name=base_80_cols, reference=dtr_base, free_raw_data=True)
    lgb_base_params = {
        "objective": "binary",
        "metric": "average_precision",
        "learning_rate": 0.05,
        "num_leaves": 63,
        "min_child_samples": 150,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "seed": SEED,
        "n_jobs": -1,
        "verbose": -1,
    }
    m_lgb_base = lgb.train(
        lgb_base_params, dtr_base, num_boost_round=500,
        valid_sets=[dva_base],
        callbacks=[lgb.early_stopping(35, verbose=False)],
    )
    prob_lgb_base = m_lgb_base.predict(X_va_base, num_iteration=m_lgb_base.best_iteration)
    t_lgb_base = time.time() - t0
    m_base_lgb, _ = evaluate_all_metrics(val_meta, prob_lgb_base)
    results.append({"Model": f"LightGBM Base 80 (iter={m_lgb_base.best_iteration})", "Features": 80, "Train_Rows": tr_n, "Time_s": round(t_lgb_base, 1), "Mem_GB": round(mem_base_gb, 2), **m_base_lgb})
    print(f"  LGB Base 80  -> PR-AUC={m_base_lgb['PR_AUC']:.4f} | ROC-AUC={m_base_lgb['ROC_AUC']:.4f} | P@250={m_base_lgb['Precision_250']:.4f} | R@250={m_base_lgb['Recall_250']:.4f} | {t_lgb_base:.1f}s")
    del X_tr_base, X_va_base, dtr_base, dva_base
    gc.collect()

    # ------------------------------------------------------------------
    # EXPERIMENT B: FULL 512 FEATURES (+ RATIOS) ON CONTROLLED TRAIN SAMPLE
    # (ALL 40,445 frauds + 360,000 sampled legit -> exact log-odds recalibration!)
    # Used to measure lift from history AND select TOP 80 features from TRAIN ONLY.
    # ------------------------------------------------------------------
    print("\n[Exp B] Sampling FULL 512 features (ALL fraud + 360k legit from train) ...")
    pos_mask_tr = y_train == 1
    neg_indices = np.flatnonzero(~pos_mask_tr)
    n_neg_sample = 360000
    neg_keep_ratio = n_neg_sample / len(neg_indices)
    chosen_neg = rng.choice(neg_indices, size=n_neg_sample, replace=False)
    keep_mask_tr = np.zeros(len(y_train), dtype=bool)
    keep_mask_tr[pos_mask_tr] = True
    keep_mask_tr[chosen_neg] = True
    y_tr_samp = y_train[keep_mask_tr]

    # Stream each parquet file and take masked rows for ALL 512 columns -> tiny ~0.8 GB matrix!
    X_tr_512 = np.empty((len(y_tr_samp), len(all_512_cols)), dtype=np.float32)
    sig_idxs_512 = [i for i, c in enumerate(all_512_cols) if c in set(signal_cols)]
    cur_raw = 0
    cur_out = 0
    for f in train_files:
        tbl = pq.read_table(f, columns=all_512_cols)
        n = tbl.num_rows
        local_mask = keep_mask_tr[cur_raw:cur_raw + n]
        m = int(local_mask.sum())
        if m > 0:
            for j, c in enumerate(all_512_cols):
                arr = tbl.column(c).to_numpy(zero_copy_only=False)[local_mask].astype(np.float32, copy=False)
                X_tr_512[cur_out:cur_out + m, j] = arr
            cur_out += m
        cur_raw += n
        del tbl
    for j in sig_idxs_512:
        cv = X_tr_512[:, j]
        cv[cv == -1.0] = np.nan

    X_tr_512, cols_512_ext = add_domain_features(X_tr_512, all_512_cols, signal_cols)
    mem_512_gb = X_tr_512.nbytes / (1024 ** 3)
    print(f"  Loaded X_tr_512: shape={X_tr_512.shape} ({mem_512_gb:.2f} GB) | neg_keep_ratio={neg_keep_ratio:.4f}")

    # Load validation full 512+ext (~1.0 GB)
    X_va_512 = load_parquet_cols(val_files, all_512_cols, signal_cols)
    X_va_512, _ = add_domain_features(X_va_512, all_512_cols, signal_cols)

    t0 = time.time()
    dtr_512 = lgb.Dataset(X_tr_512, label=y_tr_samp, feature_name=cols_512_ext, free_raw_data=False)
    dva_512 = lgb.Dataset(X_va_512, label=y_val, feature_name=cols_512_ext, reference=dtr_512, free_raw_data=False)
    m_lgb_512 = lgb.train(
        {**lgb_base_params, "colsample_bytree": 0.5, "min_child_samples": 100},
        dtr_512, num_boost_round=600,
        valid_sets=[dva_512],
        callbacks=[lgb.early_stopping(40, verbose=False)],
    )
    prob_512_raw = m_lgb_512.predict(X_va_512, num_iteration=m_lgb_512.best_iteration)
    prob_512 = recalibrate_sampled_prob(prob_512_raw, neg_keep_ratio)
    t_lgb_512 = time.time() - t0
    m_512, _ = evaluate_all_metrics(val_meta, prob_512)
    results.append({"Model": f"LightGBM All 512+ext (resamp 1:9, iter={m_lgb_512.best_iteration})", "Features": len(cols_512_ext), "Train_Rows": int(len(y_tr_samp)), "Time_s": round(t_lgb_512, 1), "Mem_GB": round(mem_512_gb, 2), **m_512})
    print(f"  LGB All 512+ -> PR-AUC={m_512['PR_AUC']:.4f} | ROC-AUC={m_512['ROC_AUC']:.4f} | P@250={m_512['Precision_250']:.4f} | R@250={m_512['Recall_250']:.4f} | {t_lgb_512:.1f}s")

    # Select TOP 80 RAW features (or raw+engineered) using GAIN importance on TRAINING model ONLY!
    gain_imp = pd.Series(m_lgb_512.feature_importance(importance_type="gain"), index=cols_512_ext).sort_values(ascending=False)
    top80_all = gain_imp.head(80).index.tolist()
    # Record which raw columns are required to compute top80_all (including ratio dependencies!)
    raw_needed = set(c for c in top80_all if c in all_512_cols)
    # Always include base deps needed for engineered ratios if selected
    ratio_deps = {
        "n_missing_signals": signal_cols,
        "amt_over_ref": ["amount_rp", "reference_amount_rp"],
        "amt_over_limit": ["amount_rp", "limit_rp"],
        "amt_over_basket": ["amount_rp", "basket_ref_rp"],
        "fee_ratio": ["service_fee_rp", "amount_rp"],
        "acct_velocity_1d_30d": ["acct_1d_txn", "acct_30d_txn"],
        "acct_velocity_3d_14d": ["acct_3d_txn", "acct_14d_txn"],
        "shop_velocity_1d_30d": ["shop_1d_txn", "shop_30d_txn"],
        "shop_velocity_3d_14d": ["shop_3d_txn", "shop_14d_txn"],
        "dev_velocity_1d_30d": ["dev_1d_txn", "dev_30d_txn"],
        "dev_velocity_3d_14d": ["dev_3d_txn", "dev_14d_txn"],
        "amt_over_acct30_mean": ["amount_rp", "acct_30d_value_k", "acct_30d_txn"],
    }
    for f_sel in top80_all:
        if f_sel in ratio_deps:
            raw_needed.update(ratio_deps[f_sel])
    raw_needed_list = sorted(raw_needed)

    # Also test XGBoost on Top-80 sampled first? No, test XGBoost on FULL 4M Top-80 right below!
    # Also quickly save a resampled LightGBM Top-80 result for direct resampling comparison!
    top80_idx_512 = [cols_512_ext.index(c) for c in top80_all]
    t0 = time.time()
    m_lgb_t80_res = lgb.train(
        {**lgb_base_params, "min_child_samples": 100},
        lgb.Dataset(X_tr_512[:, top80_idx_512], label=y_tr_samp, feature_name=top80_all),
        num_boost_round=600,
        valid_sets=[lgb.Dataset(X_va_512[:, top80_idx_512], label=y_val, feature_name=top80_all)],
        callbacks=[lgb.early_stopping(40, verbose=False)],
    )
    prob_t80_res = recalibrate_sampled_prob(m_lgb_t80_res.predict(X_va_512[:, top80_idx_512], num_iteration=m_lgb_t80_res.best_iteration), neg_keep_ratio)
    t_t80_res = time.time() - t0
    m_t80_res, _ = evaluate_all_metrics(val_meta, prob_t80_res)
    results.append({"Model": f"LightGBM Top-80 (resamp 1:9, iter={m_lgb_t80_res.best_iteration})", "Features": 80, "Train_Rows": int(len(y_tr_samp)), "Time_s": round(t_t80_res, 1), "Mem_GB": round(X_tr_512[:, top80_idx_512].nbytes / 1024**3, 2), **m_t80_res})
    print(f"  LGB Top-80 RS-> PR-AUC={m_t80_res['PR_AUC']:.4f} | ROC-AUC={m_t80_res['ROC_AUC']:.4f} | P@250={m_t80_res['Precision_250']:.4f} | R@250={m_t80_res['Recall_250']:.4f} | {t_t80_res:.1f}s")

    del X_tr_512, X_va_512, dtr_512, dva_512
    gc.collect()

    # ------------------------------------------------------------------
    # EXPERIMENT C: SELECTED TOP-80 FEATURES ON FULL 4,000,000 TRAIN ROWS!
    # Comparing LightGBM vs XGBoost vs Blend (original fraud rate!)
    # ------------------------------------------------------------------
    print(f"\n[Exp C] Loading FULL 4M train rows for Top-80 selected features ({len(raw_needed_list)} raw cols) ...")

    def load_top80(files):
        raw_m = load_parquet_cols(files, raw_needed_list, signal_cols)
        ext_m, ext_names = add_domain_features(raw_m, raw_needed_list, signal_cols)
        idx_sel = [ext_names.index(c) for c in top80_all]
        out = np.ascontiguousarray(ext_m[:, idx_sel], dtype=np.float32)
        del raw_m, ext_m
        gc.collect()
        return out

    X_tr_80 = load_top80(train_files)
    X_va_80 = load_top80(val_files)
    mem_80_gb = X_tr_80.nbytes / (1024 ** 3)
    print(f"  X_tr_80: shape={X_tr_80.shape} ({mem_80_gb:.2f} GB)")

    # C1: LightGBM Top-80 FULL 4M
    t0 = time.time()
    dtr_80 = lgb.Dataset(X_tr_80, label=y_train, feature_name=top80_all, free_raw_data=False)
    dva_80 = lgb.Dataset(X_va_80, label=y_val, feature_name=top80_all, reference=dtr_80, free_raw_data=False)
    lgb_top_params = {
        "objective": "binary",
        "metric": "average_precision",
        "learning_rate": 0.05,
        "num_leaves": 95,
        "min_child_samples": 120,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_alpha": 1.0,
        "reg_lambda": 5.0,
        "seed": SEED,
        "n_jobs": -1,
        "verbose": -1,
    }
    m_lgb_80 = lgb.train(
        lgb_top_params, dtr_80, num_boost_round=700,
        valid_sets=[dva_80],
        callbacks=[lgb.early_stopping(45, verbose=False)],
    )
    prob_lgb_80 = m_lgb_80.predict(X_va_80, num_iteration=m_lgb_80.best_iteration)
    t_lgb_80 = time.time() - t0
    m_l80, q_l80 = evaluate_all_metrics(val_meta, prob_lgb_80)
    results.append({"Model": f"LightGBM Top-80 (FULL 4M, iter={m_lgb_80.best_iteration})", "Features": 80, "Train_Rows": tr_n, "Time_s": round(t_lgb_80, 1), "Mem_GB": round(mem_80_gb, 2), **m_l80})
    print(f"  LGB Top-80 4M-> PR-AUC={m_l80['PR_AUC']:.4f} | ROC-AUC={m_l80['ROC_AUC']:.4f} | P@250={m_l80['Precision_250']:.4f} | R@250={m_l80['Recall_250']:.4f} | {t_lgb_80:.1f}s")
    del dtr_80, dva_80
    gc.collect()

    # C2: XGBoost Top-80 FULL 4M (histogram method - fast & memory efficient!)
    t0 = time.time()
    m_xgb_80 = xgb.XGBClassifier(
        objective="binary:logistic",
        eval_metric="aucpr",
        tree_method="hist",
        max_depth=7,
        learning_rate=0.05,
        n_estimators=700,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=50,
        reg_alpha=1.0,
        reg_lambda=5.0,
        early_stopping_rounds=45,
        random_state=SEED,
        n_jobs=-1,
    )
    m_xgb_80.fit(X_tr_80, y_train, eval_set=[(X_va_80, y_val)], verbose=False)
    prob_xgb_80 = m_xgb_80.predict_proba(X_va_80)[:, 1]
    t_xgb_80 = time.time() - t0
    m_x80, q_x80 = evaluate_all_metrics(val_meta, prob_xgb_80)
    results.append({"Model": f"XGBoost Top-80 (FULL 4M, iter={m_xgb_80.best_iteration})", "Features": 80, "Train_Rows": tr_n, "Time_s": round(t_xgb_80, 1), "Mem_GB": round(mem_80_gb, 2), **m_x80})
    print(f"  XGB Top-80 4M-> PR-AUC={m_x80['PR_AUC']:.4f} | ROC-AUC={m_x80['ROC_AUC']:.4f} | P@250={m_x80['Precision_250']:.4f} | R@250={m_x80['Recall_250']:.4f} | {t_xgb_80:.1f}s")

    # C3: Blend 50/50 LightGBM + XGBoost
    prob_blend = 0.5 * prob_lgb_80 + 0.5 * prob_xgb_80
    m_bl, q_bl = evaluate_all_metrics(val_meta, prob_blend)
    results.append({"Model": "Blend (50% LGB + 50% XGB, Top-80 FULL 4M)", "Features": 80, "Train_Rows": tr_n, "Time_s": round(t_lgb_80 + t_xgb_80, 1), "Mem_GB": round(mem_80_gb, 2), **m_bl})
    print(f"  Blend 50/50  -> PR-AUC={m_bl['PR_AUC']:.4f} | ROC-AUC={m_bl['ROC_AUC']:.4f} | P@250={m_bl['Precision_250']:.4f} | R@250={m_bl['Recall_250']:.4f}")

    # Pick best by primary metric PR-AUC
    final_cands = [
        ("LGB Top-80 FULL 4M", m_l80["PR_AUC"], prob_lgb_80, q_l80),
        ("XGB Top-80 FULL 4M", m_x80["PR_AUC"], prob_xgb_80, q_x80),
        ("Blend (50% LGB + 50% XGB)", m_bl["PR_AUC"], prob_blend, q_bl),
    ]
    best_name, best_prauc, best_prob, best_q = sorted(final_cands, key=lambda x: x[1], reverse=True)[0]
    print(f"\n>>> WINNER on validation (PR-AUC): {best_name} (PR-AUC={best_prauc:.4f}, P@250={best_q['precision_at_250']:.4f}, R@250={best_q['recall_at_250']:.4f})")

    # Error analysis: 1 high-confidence FALSE ALARM (FP in top-250) & 1 hard MISSED CASE (FN outside top-250)
    fa_row = best_q["false_alarms_df"].sort_values("prob", ascending=False).iloc[0]
    fn_row = best_q["missed_df"].sort_values("prob", ascending=True).iloc[0]

    def fetch_case_features(event_id):
        cols_q = ", ".join(["event_id", "day", "second", "is_fraud", "amount_rp", "hour", "guest_device",
                            "account_age_days", "device_age_days", "merchant_age_days", "travel_km",
                            "acct_1d_txn", "acct_7d_txn", "acct_30d_txn", "dev_1d_txn", "shop_7d_txn",
                            "signal_01", "signal_06", "signal_12"])
        row = con.execute(f"SELECT {cols_q} FROM read_parquet('{d}/validation/*.parquet') WHERE event_id = {int(event_id)}").df().iloc[0]
        return {k: (None if pd.isna(v) else float(v) if isinstance(v, (np.floating, float)) else int(v)) for k, v in row.to_dict().items()}

    fa_detail = fetch_case_features(fa_row["event_id"])
    fa_detail["predicted_prob"] = round(float(fa_row["prob"]), 5)
    fa_detail["rank_in_day"] = int(fa_row["rank_day"]) + 1

    fn_detail = fetch_case_features(fn_row["event_id"])
    fn_detail["predicted_prob"] = round(float(fn_row["prob"]), 5)
    fn_detail["rank_in_day"] = int(fn_row["rank_day"]) + 1

    # Also compute capacity trade-off curve for K = [100, 150, 250, 400, 500, 750, 1000]
    tradeoff = []
    for cap in [100, 150, 250, 400, 500, 750, 1000]:
        qc = simulate_daily_queue(val_meta, best_prob, k=cap)
        tradeoff.append({
            "daily_capacity": cap,
            "precision": qc["precision_at_250"],
            "recall": qc["recall_at_250"],
            "TP": qc["TP_caught"],
            "FP": qc["FP_false_alarms"],
            "FN": qc["FN_missed"],
        })

    # ------------------------------------------------------------------
    # REFIT ON TRAIN + VALIDATION (4,500,000 rows) -> SCORE TEST (500,000 rows)
    # ------------------------------------------------------------------
    print("\nRefitting winning config on TRAIN + VALIDATION (4.5M rows) ...")
    X_full_80 = np.vstack([X_tr_80, X_va_80])
    y_full = np.concatenate([y_train, y_val])
    del X_tr_80, X_va_80
    gc.collect()

    test_meta = load_meta(test_files, has_label=False)
    X_te_80 = load_top80(test_files)

    t0 = time.time()
    n_lgb = max(80, int(m_lgb_80.best_iteration))
    d_full = lgb.Dataset(X_full_80, label=y_full, feature_name=top80_all, free_raw_data=True)
    m_lgb_refit = lgb.train(lgb_top_params, d_full, num_boost_round=n_lgb)
    test_prob_lgb = m_lgb_refit.predict(X_te_80)
    m_lgb_refit.save_model(os.path.join(model_dir, "task1_lgb_top80.txt"))

    if "Blend" in best_name or "XGB" in best_name:
        n_xgb = max(80, int(m_xgb_80.best_iteration))
        m_xgb_refit = xgb.XGBClassifier(
            objective="binary:logistic", eval_metric="aucpr", tree_method="hist",
            max_depth=7, learning_rate=0.05, n_estimators=n_xgb,
            subsample=0.8, colsample_bytree=0.8, min_child_weight=50,
            reg_alpha=1.0, reg_lambda=5.0, random_state=SEED, n_jobs=-1,
        )
        m_xgb_refit.fit(X_full_80, y_full, verbose=False)
        test_prob_xgb = m_xgb_refit.predict_proba(X_te_80)[:, 1]
        m_xgb_refit.save_model(os.path.join(model_dir, "task1_xgb_top80.json"))
        final_test_prob = 0.5 * test_prob_lgb + 0.5 * test_prob_xgb if "Blend" in best_name else test_prob_xgb
    else:
        final_test_prob = test_prob_lgb

    t_refit = time.time() - t0
    final_test_prob = np.clip(final_test_prob, 1e-6, 1.0 - 1e-6)
    print(f"Refit + test scoring done in {t_refit:.1f}s")

    # Write prediksi_klasifikasi.csv matching sample_submission.csv
    sub_df = pd.DataFrame({
        "event_id": test_meta["event_id"].to_numpy(),
        "probability": np.round(final_test_prob, 6),
    })
    tmpl = pd.read_csv(os.path.join(data_dir, "sample_submission.csv"), usecols=["event_id"])
    sub_df = tmpl.merge(sub_df, on="event_id", how="left")
    assert sub_df["probability"].isna().sum() == 0
    sub_df.to_csv(sub_path, index=False, float_format="%.6f")
    print(f"Saved {sub_path}: {len(sub_df):,} rows | mean_prob={sub_df['probability'].mean():.5f}")

    # Visualizations
    df_res = pd.DataFrame(results)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.7))
    short = ["SGD\nBase 80", "LGB\nBase 80", "LGB All\n512+ext", "LGB Top80\nResamp", "LGB Top80\nFull 4M", "XGB Top80\nFull 4M", "Blend\nTop80 4M"]
    y_p = np.arange(len(short))
    axes[0].barh(y_p, df_res["PR_AUC"], color=["#adb5bd", "#6c757d", "#e9c46a", "#f4a261", "#457b9d", "#2a9d8f", "#1d3557"])
    axes[0].set_yticks(y_p)
    axes[0].set_yticklabels(short, fontsize=8)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("PR-AUC (Average Precision)")
    axes[0].set_title("Task 1 (Fraud): Perbandingan PR-AUC Validasi")
    for i, v in enumerate(df_res["PR_AUC"]):
        axes[0].text(v + 0.005, i, f"{v:.4f}", va="center", fontsize=8)

    axes[1].barh(y_p, df_res["Recall_250"] * 100, color=["#adb5bd", "#6c757d", "#e9c46a", "#f4a261", "#457b9d", "#2a9d8f", "#1d3557"])
    axes[1].set_yticks(y_p)
    axes[1].set_yticklabels([""] * len(short))
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Recall@250 / Hari (%)")
    axes[1].set_title("Recall pada Antrean 250 Transaksi/Hari")
    for i, v in enumerate(df_res["Recall_250"] * 100):
        axes[1].text(v + 0.5, i, f"{v:.1f}%", va="center", fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "task1_model_comparison.png"), dpi=160)
    plt.close()

    # Daily review performance + Capacity trade-off
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4))
    ds = best_q["daily_stats"]
    axes[0].bar(ds["day"], ds["total_fraud"], color="#e9ecef", edgecolor="#adb5bd", label="Total Fraud/Hari")
    axes[0].bar(ds["day"], ds["caught"], color="#2a9d8f", label="Tertangkap (Top-250)")
    axes[0].set_xlabel("Hari Validasi (161-180)")
    axes[0].set_ylabel("Jumlah Transaksi Fraud")
    axes[0].set_title(f"Simulasi Antrean 250/Hari ({best_name})")
    axes[0].legend(fontsize=8)

    caps = [t["daily_capacity"] for t in tradeoff]
    axes[1].plot(caps, [t["precision"] * 100 for t in tradeoff], "o-", color="#e76f51", linewidth=2, label="Precision (%)")
    axes[1].plot(caps, [t["recall"] * 100 for t in tradeoff], "s-", color="#2a9d8f", linewidth=2, label="Recall (%)")
    axes[1].axvline(250, color="gray", linestyle="--", label="Kapasitas tim (250)")
    axes[1].set_xlabel("Kapasitas Tinjauan per Hari")
    axes[1].set_ylabel("Persentase (%)")
    axes[1].set_title("Trade-Off Precision vs Recall terhadap Kapasitas Harian")
    axes[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "task1_daily_queue_tradeoff.png"), dpi=160)
    plt.close()

    # Top 15 features by gain
    top15 = gain_imp.head(15).sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    top15.plot(kind="barh", color="#1d3557", ax=ax)
    ax.set_title("Task 1 (Fraud): 15 Fitur Terpenting (Gain Importance, Train Only)")
    ax.set_xlabel("Total Gain")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "task1_feature_importance.png"), dpi=160)
    plt.close()

    summary = {
        "hardware": f"{platform.processor()} ({os.cpu_count()} threads)",
        "seed": SEED,
        "train_rows": int(tr_n),
        "train_fraud": int(tr_pos),
        "train_fraud_rate_pct": round(tr_rate * 100, 4),
        "val_rows": int(va_n),
        "val_fraud": int(va_pos),
        "val_fraud_rate_pct": round(va_rate * 100, 4),
        "test_rows": int(te_n),
        "max_oracle_recall_at_250_pct": round(min(1.0, (250 * 20) / va_pos) * 100, 2),
        "signal_missing_minus1_audit": signal_audit,
        "best_model": best_name,
        "models": results,
        "top80_selected_features": top80_all,
        "top15_features_gain": {k: round(float(v), 2) for k, v in gain_imp.head(15).items()},
        "capacity_tradeoff": tradeoff,
        "false_alarm_example": fa_detail,
        "missed_case_example": fn_detail,
        "refit_time_s": round(t_refit, 2),
        "test_prob_mean": round(float(final_test_prob.mean()), 5),
        "test_prob_p99": round(float(np.percentile(final_test_prob, 99)), 5),
        "total_runtime_s": round(time.time() - t_start, 2),
    }
    with open(os.path.join(out_dir, "task1_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\nTask 1 DONE in {summary['total_runtime_s']:.1f}s!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=r"C:\Users\ASUS\.gemini\antigravity\scratch\uas_ml_data\fraud\Fraud_Mahasiswa")
    parser.add_argument("--out-dir", default=r"C:\Users\ASUS\.gemini\antigravity\scratch\uas-ml\code\outputs")
    parser.add_argument("--model-dir", default=r"C:\Users\ASUS\.gemini\antigravity\scratch\uas-ml\code\models")
    parser.add_argument("--sub-path", default=r"C:\Users\ASUS\.gemini\antigravity\scratch\uas-ml\prediksi_klasifikasi.csv")
    args = parser.parse_args()
    run_task1(args.data_dir, args.out_dir, args.model_dir, args.sub_path)
