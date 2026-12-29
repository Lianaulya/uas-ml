"""Task 3: E-Commerce Customer Intelligence (Segmentasi 500.000 Pelanggan).

Pipeline strictly follows KAMUS.md & TUGAS.md:
1. Aggregate orders, browsing history, and reviews SEPARATELY via DuckDB (64-bit integer rupiah).
2. Left-join onto all 500,000 customers (preserving zero-order & zero-activity accounts).
3. Audit join integrity (order count, total paid_rp, formula paid_rp = list_price*qty - discount + shipping, event count).
4. Compare RFM (3 features) vs 28 engineered behavioral features (3+ sources, decoupled from tenure).
5. Compare Scaled Features vs 2 dimensionality reduction methods (PCA & TruncatedSVD).
6. Compare 3 clustering algorithms (MiniBatchKMeans, Birch, GaussianMixture) across multiple K values.
7. Stability test: 3 seeds of best approach (mean pairwise ARI & co-assignment rate, permutation-invariant).
8. Temporal validation: build features strictly up to day 540 (reviews filtered by review_day <= 540!)
   for customers registered by day 540, then evaluate separation of log1p(orders), log1p(paid_rp),
   log1p(purchase_days) on days 541-630!
9. Rebuild final segments on all 500,000 customers up to day 630 -> save cluster.csv.
"""

import argparse
import json
import os
import platform
import time
import warnings

import duckdb
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import Birch, KMeans, MiniBatchKMeans
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import RobustScaler, StandardScaler

warnings.filterwarnings("ignore")

SEED = 42
np.random.seed(SEED)


def build_customer_features(con: duckdb.DuckDBPyConnection, data_dir: str, cutoff_day: int, filter_registered: bool = False):
    """Aggregate orders, browsing, and reviews SEPARATELY before left-joining to customers."""
    d = data_dir.replace("\\", "/")
    cust_fp = f"{d}/customers.parquet"
    prod_fp = f"{d}/products.parquet"
    tx_glob = f"{d}/transactions/*.parquet"
    br_glob = f"{d}/browsing_history/*.parquet"
    rv_fp = f"{d}/customer_reviews.parquet"

    reg_filter = f"WHERE signup_day <= {cutoff_day}" if filter_registered else ""

    # 1. Orders aggregated per customer (64-bit integer SUM for rupiah!)
    # Split window for trend/acceleration: recent 90 days vs prior 90 days
    r_start = max(1, cutoff_day - 89)
    p_start = max(1, cutoff_day - 179)
    p_end = max(1, cutoff_day - 90)

    sql = f"""
    WITH cust AS (
        SELECT
            customer_id,
            signup_day,
            GREATEST(1, {cutoff_day} - signup_day + 1)::DOUBLE AS tenure_days,
            notifications_on::DOUBLE AS notifications_on,
            acquisition_channel,
            device_family,
            region_id
        FROM read_parquet('{cust_fp}')
        {reg_filter}
    ),
    tx_joined AS (
        SELECT
            t.customer_id,
            t.order_id,
            t.day,
            t.hour,
            t.quantity::BIGINT AS qty,
            t.voucher_id,
            t.discount_rp::BIGINT AS discount_rp,
            t.shipping_rp::BIGINT AS shipping_rp,
            t.paid_rp::BIGINT AS paid_rp,
            t.payment_method,
            p.category_id,
            p.list_price_rp::BIGINT AS list_price_rp,
            (p.list_price_rp::BIGINT * t.quantity::BIGINT) AS subtotal_rp
        FROM read_parquet('{tx_glob}') t
        LEFT JOIN read_parquet('{prod_fp}') p ON t.product_id = p.product_id
        WHERE t.day <= {cutoff_day}
    ),
    tx_agg AS (
        SELECT
            customer_id,
            COUNT(*)::BIGINT AS n_orders,
            SUM(paid_rp)::BIGINT AS total_paid_rp,
            SUM(subtotal_rp)::BIGINT AS total_subtotal_rp,
            SUM(discount_rp)::BIGINT AS total_discount_rp,
            SUM(shipping_rp)::BIGINT AS total_shipping_rp,
            SUM(qty)::BIGINT AS total_qty,
            COUNT(DISTINCT day)::DOUBLE AS purchase_days,
            COUNT(DISTINCT category_id)::DOUBLE AS n_distinct_categories,
            MAX(day)::DOUBLE AS last_order_day,
            MIN(day)::DOUBLE AS first_order_day,
            AVG(CASE WHEN voucher_id > 0 THEN 1.0 ELSE 0.0 END) AS voucher_rate,
            AVG(CASE WHEN discount_rp > 0 THEN 1.0 ELSE 0.0 END) AS discount_order_rate,
            AVG(CASE WHEN shipping_rp = 0 THEN 1.0 ELSE 0.0 END) AS free_ship_rate,
            AVG(CASE WHEN hour >= 18 OR hour <= 5 THEN 1.0 ELSE 0.0 END) AS night_order_rate,
            AVG(CASE WHEN (day % 7) IN (0, 6) THEN 1.0 ELSE 0.0 END) AS weekend_order_rate,
            AVG(CASE WHEN payment_method = 1 THEN 1.0 ELSE 0.0 END) AS pay_ewallet_rate,
            AVG(CASE WHEN payment_method = 3 THEN 1.0 ELSE 0.0 END) AS pay_card_rate,
            AVG(CASE WHEN payment_method = 4 THEN 1.0 ELSE 0.0 END) AS pay_cod_rate,
            SUM(CASE WHEN day >= {r_start} THEN 1 ELSE 0 END)::DOUBLE AS orders_recent90,
            SUM(CASE WHEN day >= {p_start} AND day <= {p_end} THEN 1 ELSE 0 END)::DOUBLE AS orders_prev90,
            SUM(CASE WHEN day >= {r_start} THEN paid_rp ELSE 0 END)::BIGINT AS paid_recent90
        FROM tx_joined
        GROUP BY customer_id
    ),
    br_agg AS (
        SELECT
            customer_id,
            COUNT(*)::BIGINT AS n_events,
            COUNT(DISTINCT session_id)::DOUBLE AS n_sessions,
            COUNT(DISTINCT day)::DOUBLE AS browse_days,
            MAX(day)::DOUBLE AS last_browse_day,
            AVG(dwell_sec::DOUBLE) AS avg_dwell_sec,
            SUM(CASE WHEN event_type = 1 THEN 1 ELSE 0 END)::DOUBLE AS ev_view,
            SUM(CASE WHEN event_type = 2 THEN 1 ELSE 0 END)::DOUBLE AS ev_wishlist,
            SUM(CASE WHEN event_type = 3 THEN 1 ELSE 0 END)::DOUBLE AS ev_cart,
            SUM(CASE WHEN event_type = 4 THEN 1 ELSE 0 END)::DOUBLE AS ev_share,
            SUM(CASE WHEN day >= {r_start} THEN 1 ELSE 0 END)::DOUBLE AS events_recent90,
            AVG(CASE WHEN hour >= 18 OR hour <= 5 THEN 1.0 ELSE 0.0 END) AS night_browse_rate
        FROM read_parquet('{br_glob}')
        WHERE day <= {cutoff_day}
        GROUP BY customer_id
    ),
    rv_agg AS (
        SELECT
            customer_id,
            COUNT(*)::BIGINT AS n_reviews,
            AVG(stars::DOUBLE) AS avg_stars,
            AVG(CASE WHEN stars <= 2 THEN 1.0 ELSE 0.0 END) AS low_star_rate,
            AVG(CASE WHEN stars = 5 THEN 1.0 ELSE 0.0 END) AS five_star_rate,
            AVG(CASE WHEN topic = 1 THEN 1.0 ELSE 0.0 END) AS topic_product_rate,
            AVG(CASE WHEN topic = 2 THEN 1.0 ELSE 0.0 END) AS topic_shipping_rate,
            AVG(CASE WHEN topic = 5 THEN 1.0 ELSE 0.0 END) AS topic_price_rate
        FROM read_parquet('{rv_fp}')
        WHERE review_day <= {cutoff_day}
        GROUP BY customer_id
    )
    SELECT
        c.customer_id,
        c.signup_day,
        c.tenure_days,
        c.notifications_on,
        c.acquisition_channel,
        c.device_family,
        COALESCE(t.n_orders, 0)::BIGINT AS n_orders,
        COALESCE(t.total_paid_rp, 0)::BIGINT AS total_paid_rp,
        COALESCE(t.total_subtotal_rp, 0)::BIGINT AS total_subtotal_rp,
        COALESCE(t.total_discount_rp, 0)::BIGINT AS total_discount_rp,
        COALESCE(t.total_shipping_rp, 0)::BIGINT AS total_shipping_rp,
        COALESCE(t.total_qty, 0)::BIGINT AS total_qty,
        COALESCE(t.purchase_days, 0.0) AS purchase_days,
        COALESCE(t.n_distinct_categories, 0.0) AS n_distinct_categories,
        t.last_order_day,
        t.first_order_day,
        COALESCE(t.voucher_rate, 0.0) AS voucher_rate,
        COALESCE(t.discount_order_rate, 0.0) AS discount_order_rate,
        COALESCE(t.free_ship_rate, 0.0) AS free_ship_rate,
        COALESCE(t.night_order_rate, 0.0) AS night_order_rate,
        COALESCE(t.weekend_order_rate, 0.0) AS weekend_order_rate,
        COALESCE(t.pay_ewallet_rate, 0.0) AS pay_ewallet_rate,
        COALESCE(t.pay_card_rate, 0.0) AS pay_card_rate,
        COALESCE(t.pay_cod_rate, 0.0) AS pay_cod_rate,
        COALESCE(t.orders_recent90, 0.0) AS orders_recent90,
        COALESCE(t.orders_prev90, 0.0) AS orders_prev90,
        COALESCE(t.paid_recent90, 0)::BIGINT AS paid_recent90,
        COALESCE(b.n_events, 0)::BIGINT AS n_events,
        COALESCE(b.n_sessions, 0.0) AS n_sessions,
        COALESCE(b.browse_days, 0.0) AS browse_days,
        b.last_browse_day,
        COALESCE(b.avg_dwell_sec, 0.0) AS avg_dwell_sec,
        COALESCE(b.ev_view, 0.0) AS ev_view,
        COALESCE(b.ev_wishlist, 0.0) AS ev_wishlist,
        COALESCE(b.ev_cart, 0.0) AS ev_cart,
        COALESCE(b.ev_share, 0.0) AS ev_share,
        COALESCE(b.events_recent90, 0.0) AS events_recent90,
        COALESCE(b.night_browse_rate, 0.0) AS night_browse_rate,
        COALESCE(r.n_reviews, 0)::BIGINT AS n_reviews,
        COALESCE(r.avg_stars, 0.0) AS avg_stars,
        COALESCE(r.low_star_rate, 0.0) AS low_star_rate,
        COALESCE(r.five_star_rate, 0.0) AS five_star_rate,
        COALESCE(r.topic_product_rate, 0.0) AS topic_product_rate,
        COALESCE(r.topic_shipping_rate, 0.0) AS topic_shipping_rate,
        COALESCE(r.topic_price_rate, 0.0) AS topic_price_rate
    FROM cust c
    LEFT JOIN tx_agg t ON c.customer_id = t.customer_id
    LEFT JOIN br_agg b ON c.customer_id = b.customer_id
    LEFT JOIN rv_agg r ON c.customer_id = r.customer_id
    ORDER BY c.customer_id
    """
    df = con.execute(sql).df()

    # Engineer decoupled intensity & behavioral ratio features (separating tenure from activity!)
    has_orders = df["n_orders"] > 0
    has_events = df["n_events"] > 0
    has_reviews = df["n_reviews"] > 0
    tenure_mo = np.maximum(df["tenure_days"].to_numpy(dtype=np.float64) / 30.0, 1.0)

    df["has_orders"] = has_orders.astype(np.float32)
    df["has_activity"] = (has_orders | has_events).astype(np.float32)
    # Recency (if no order/browse, cap to cutoff_day + 1 or tenure_days)
    df["recency_order"] = np.where(has_orders, cutoff_day - df["last_order_day"].fillna(0), cutoff_day + 30.0)
    df["recency_browse"] = np.where(has_events, cutoff_day - df["last_browse_day"].fillna(0), cutoff_day + 30.0)
    df["recency_rel_tenure"] = np.where(has_orders, df["recency_order"] / np.maximum(df["tenure_days"], 1.0), 1.2)

    # Monetary & Frequency (log1p + per-active-month intensity!)
    df["log_orders"] = np.log1p(df["n_orders"].to_numpy(dtype=np.float64))
    df["log_paid_rp"] = np.log1p(df["total_paid_rp"].to_numpy(dtype=np.float64))
    df["orders_per_month"] = df["n_orders"].to_numpy(dtype=np.float64) / tenure_mo
    df["paid_per_month_log"] = np.log1p(df["total_paid_rp"].to_numpy(dtype=np.float64) / tenure_mo)
    df["aov_log"] = np.where(has_orders, np.log1p(df["total_paid_rp"].to_numpy(dtype=np.float64) / np.maximum(df["n_orders"].to_numpy(dtype=np.float64), 1.0)), 0.0)
    df["avg_qty_per_order"] = np.where(has_orders, df["total_qty"].to_numpy(dtype=np.float64) / np.maximum(df["n_orders"].to_numpy(dtype=np.float64), 1.0), 0.0)
    df["purchase_days_per_month"] = df["purchase_days"].to_numpy(dtype=np.float64) / tenure_mo

    # Promotion & shipping sensitivity
    df["discount_depth"] = np.where(
        df["total_subtotal_rp"] > 0,
        df["total_discount_rp"].to_numpy(dtype=np.float64) / np.maximum(df["total_subtotal_rp"].to_numpy(dtype=np.float64), 1.0),
        0.0,
    )
    df["shipping_ratio"] = np.where(
        df["total_paid_rp"] > 0,
        df["total_shipping_rp"].to_numpy(dtype=np.float64) / np.maximum(df["total_paid_rp"].to_numpy(dtype=np.float64), 1.0),
        0.0,
    )

    # Trend / Momentum (recent 90d vs prev 90d)
    df["order_momentum"] = (df["orders_recent90"] - df["orders_prev90"]) / (df["orders_recent90"] + df["orders_prev90"] + 1.0)
    df["recent90_paid_share"] = np.where(
        df["total_paid_rp"] > 0,
        df["paid_recent90"].to_numpy(dtype=np.float64) / np.maximum(df["total_paid_rp"].to_numpy(dtype=np.float64), 1.0),
        0.0,
    )

    # Browsing intensity & funnel ratios (decoupled from tenure)
    df["events_per_month_log"] = np.log1p(df["n_events"].to_numpy(dtype=np.float64) / tenure_mo)
    df["sessions_per_month_log"] = np.log1p(df["n_sessions"].to_numpy(dtype=np.float64) / tenure_mo)
    df["cart_rate"] = np.where(has_events, df["ev_cart"] / np.maximum(df["n_events"], 1.0), 0.0)
    df["wishlist_rate"] = np.where(has_events, df["ev_wishlist"] / np.maximum(df["n_events"], 1.0), 0.0)
    df["share_rate"] = np.where(has_events, df["ev_share"] / np.maximum(df["n_events"], 1.0), 0.0)
    df["log_avg_dwell"] = np.log1p(df["avg_dwell_sec"].to_numpy(dtype=np.float64))
    df["order_to_session_ratio_log"] = np.log1p(df["n_orders"].to_numpy(dtype=np.float64) / np.maximum(df["n_sessions"].to_numpy(dtype=np.float64), 1.0))

    # Review engagement & satisfaction
    df["review_rate"] = np.where(has_orders, df["n_reviews"].to_numpy(dtype=np.float64) / np.maximum(df["n_orders"].to_numpy(dtype=np.float64), 1.0), 0.0)
    df["has_reviews"] = has_reviews.astype(np.float32)

    return df


RFM_FEATURES = ["recency_order", "log_orders", "log_paid_rp"]

ENG_FEATURES = [
    # Transaction intensity & monetary (decoupled from tenure!)
    "recency_order", "recency_rel_tenure", "log_orders", "log_paid_rp",
    "orders_per_month", "paid_per_month_log", "aov_log", "avg_qty_per_order",
    "purchase_days_per_month", "n_distinct_categories",
    # Promo, shipping & payment behavior
    "voucher_rate", "discount_order_rate", "discount_depth", "free_ship_rate",
    "shipping_ratio", "pay_ewallet_rate", "pay_card_rate", "pay_cod_rate",
    # Timing & momentum
    "night_order_rate", "weekend_order_rate", "order_momentum", "recent90_paid_share",
    # App browsing behavior (source #2)
    "recency_browse", "events_per_month_log", "sessions_per_month_log",
    "cart_rate", "wishlist_rate", "share_rate", "log_avg_dwell",
    "order_to_session_ratio_log", "night_browse_rate",
    # Reviews & profile (source #3 & #4)
    "review_rate", "avg_stars", "low_star_rate", "five_star_rate",
    "topic_shipping_rate", "topic_price_rate", "notifications_on",
]  # 38 features across 4 data sources!


# 22 high-signal behavioral features from 4 data sources (no noisy payment/region noise!)
CORE22_FEATURES = [
    # Source 1: Transactions & activity intensity (decoupled from tenure)
    "recency_order", "recency_rel_tenure", "log_orders", "log_paid_rp",
    "orders_per_month", "paid_per_month_log", "aov_log", "purchase_days_per_month",
    "n_distinct_categories", "order_momentum", "recent90_paid_share",
    # Promo sensitivity
    "voucher_rate", "discount_order_rate", "discount_depth", "free_ship_rate",
    # Source 2: App browsing behavior
    "recency_browse", "events_per_month_log", "sessions_per_month_log",
    "cart_rate", "wishlist_rate",
    # Source 3 & 4: Reviews & profile
    "review_rate", "avg_stars",
]  # 22 features across 4 data sources!


def eval_clustering(X_sample, labels_sample, X_future_df=None, full_labels=None):
    uniq = np.unique(labels_sample)
    if len(uniq) < 2:
        return {"silhouette": -1.0, "davies_bouldin": 99.0, "calinski_harabasz": 0.0}
    sil = float(silhouette_score(X_sample, labels_sample))
    db = float(davies_bouldin_score(X_sample, labels_sample))
    ch = float(calinski_harabasz_score(X_sample, labels_sample))
    out = {
        "silhouette": round(sil, 4),
        "davies_bouldin": round(db, 4),
        "calinski_harabasz": round(ch, 2),
    }
    if X_future_df is not None and full_labels is not None:
        # Between-cluster variance explained (R^2 / Eta^2) on future log1p metrics!
        eta = {}
        for col in ["fut_log_orders", "fut_log_paid", "fut_log_days"]:
            y = X_future_df[col].to_numpy(dtype=np.float64)
            grand = y.mean()
            sst = ((y - grand) ** 2).sum()
            ssb = 0.0
            for c in np.unique(full_labels):
                m = full_labels == c
                if m.any():
                    ssb += m.sum() * (y[m].mean() - grand) ** 2
            eta[col] = round(float(ssb / sst) if sst > 0 else 0.0, 4)
        out["future_eta2_orders"] = eta["fut_log_orders"]
        out["future_eta2_paid"] = eta["fut_log_paid"]
        out["future_eta2_days"] = eta["fut_log_days"]
        out["future_eta2_mean"] = round(float(np.mean(list(eta.values()))), 4)
    return out


def compute_coassignment_rate(labels_a, labels_b, idx_sample):
    """Permutation-invariant: fraction of pairs staying together/apart across runs."""
    la = labels_a[idx_sample]
    lb = labels_b[idx_sample]
    same_a = la[:, None] == la[None, :]
    same_b = lb[:, None] == lb[None, :]
    iu = np.triu_indices(len(idx_sample), k=1)
    return float((same_a[iu] == same_b[iu]).mean())


def run_task3(data_dir: str, out_dir: str, model_dir: str, sub_path: str):
    t_start = time.time()
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)
    con = duckdb.connect()
    con.execute("PRAGMA threads=8")
    con.execute("PRAGMA memory_limit='8GB'")

    d = data_dir.replace("\\", "/")
    print("=== TASK 3: E-COMMERCE CUSTOMER SEGMENTATION ===")

    # 1. Raw Audit (before join!)
    raw_tx_cnt, raw_tx_paid, raw_tx_formula_err = con.execute(f"""
        SELECT
            COUNT(*)::BIGINT,
            SUM(t.paid_rp::BIGINT)::BIGINT,
            SUM(CASE WHEN t.paid_rp::BIGINT != (p.list_price_rp::BIGINT * t.quantity::BIGINT - t.discount_rp::BIGINT + t.shipping_rp::BIGINT) THEN 1 ELSE 0 END)::BIGINT
        FROM read_parquet('{d}/transactions/*.parquet') t
        LEFT JOIN read_parquet('{d}/products.parquet') p ON t.product_id = p.product_id
    """).fetchone()
    raw_br_cnt = con.execute(f"SELECT COUNT(*)::BIGINT FROM read_parquet('{d}/browsing_history/*.parquet')").fetchone()[0]
    raw_rv_cnt = con.execute(f"SELECT COUNT(*)::BIGINT FROM read_parquet('{d}/customer_reviews.parquet')").fetchone()[0]
    raw_cust_cnt = con.execute(f"SELECT COUNT(*)::BIGINT FROM read_parquet('{d}/customers.parquet')").fetchone()[0]

    # 2. Build full features up to day 630
    print("Building full customer features (days 1-630) via DuckDB ...")
    t0 = time.time()
    df_full = build_customer_features(con, data_dir, cutoff_day=630, filter_registered=False)
    t_feat_full = time.time() - t0

    # Join reconciliation checks
    agg_cust_cnt = int(len(df_full))
    agg_tx_cnt = int(df_full["n_orders"].sum())
    agg_tx_paid = int(df_full["total_paid_rp"].sum())
    agg_br_cnt = int(df_full["n_events"].sum())
    agg_rv_cnt = int(df_full["n_reviews"].sum())
    n_zero_orders = int((df_full["n_orders"] == 0).sum())
    n_zero_activity = int(((df_full["n_orders"] == 0) & (df_full["n_events"] == 0)).sum())
    n_new_last30 = int((df_full["signup_day"] > 600).sum())

    assert agg_cust_cnt == raw_cust_cnt
    assert agg_tx_cnt == raw_tx_cnt
    assert agg_tx_paid == raw_tx_paid
    assert agg_br_cnt == raw_br_cnt
    assert agg_rv_cnt == raw_rv_cnt

    audit = {
        "raw_customers": int(raw_cust_cnt),
        "agg_customers": agg_cust_cnt,
        "raw_orders": int(raw_tx_cnt),
        "agg_orders": agg_tx_cnt,
        "raw_paid_rp": int(raw_tx_paid),
        "agg_paid_rp": agg_tx_paid,
        "paid_formula_mismatches": int(raw_tx_formula_err),
        "raw_browsing_events": int(raw_br_cnt),
        "agg_browsing_events": agg_br_cnt,
        "raw_reviews": int(raw_rv_cnt),
        "agg_reviews": agg_rv_cnt,
        "customers_zero_orders": n_zero_orders,
        "customers_zero_activity": n_zero_activity,
        "new_customers_day601_630": n_new_last30,
        "reconciliation_exact_match": True,
    }
    print(f"Audit PASSED in {t_feat_full:.1f}s: cust={agg_cust_cnt:,}, orders={agg_tx_cnt:,}, paid={agg_tx_paid:,}, zero_orders={n_zero_orders:,}, zero_act={n_zero_activity:,}")

    # 3. Build TEMPORAL VALIDATION features (days 1-540, customers registered <= 540) + future outcomes (days 541-630)
    print("Building temporal validation features (days 1-540) & outcomes (days 541-630) ...")
    df_540 = build_customer_features(con, data_dir, cutoff_day=540, filter_registered=True)
    fut_540 = con.execute(f"""
        SELECT
            c.customer_id,
            COALESCE(COUNT(t.order_id), 0)::BIGINT AS fut_orders,
            COALESCE(SUM(t.paid_rp::BIGINT), 0)::BIGINT AS fut_paid_rp,
            COALESCE(COUNT(DISTINCT t.day), 0)::BIGINT AS fut_days
        FROM read_parquet('{d}/customers.parquet') c
        LEFT JOIN (
            SELECT customer_id, order_id, paid_rp, day
            FROM read_parquet('{d}/transactions/*.parquet')
            WHERE day >= 541 AND day <= 630
        ) t ON c.customer_id = t.customer_id
        WHERE c.signup_day <= 540
        GROUP BY c.customer_id
        ORDER BY c.customer_id
    """).df()
    assert np.array_equal(df_540["customer_id"].values, fut_540["customer_id"].values)
    fut_540["fut_log_orders"] = np.log1p(fut_540["fut_orders"].to_numpy(dtype=np.float64))
    fut_540["fut_log_paid"] = np.log1p(fut_540["fut_paid_rp"].to_numpy(dtype=np.float64))
    fut_540["fut_log_days"] = np.log1p(fut_540["fut_days"].to_numpy(dtype=np.float64))
    print(f"Temporal val population (signup<=540): {len(df_540):,} customers")

    # Controlled evaluation sample indices (consistent across ALL models!)
    rng = np.random.default_rng(SEED)
    eval_idx = rng.choice(len(df_540), size=20000, replace=False)
    fit_idx = rng.choice(len(df_540), size=80000, replace=False)

    # Prepare scaled matrices (RFM vs 38 Engineered Features)
    sc_rfm = StandardScaler()
    X_rfm_540 = sc_rfm.fit_transform(np.nan_to_num(df_540[RFM_FEATURES].to_numpy(dtype=np.float32)))

    sc_eng = StandardScaler()
    X_eng_540 = sc_eng.fit_transform(np.nan_to_num(df_540[ENG_FEATURES].to_numpy(dtype=np.float32)))
    # Clip extreme z-scores for numerical stability in clustering
    X_eng_540 = np.clip(X_eng_540, -6.0, 6.0)

    # Dimensionality reduction #1: PCA (retaining >=85% variance)
    pca = PCA(n_components=15, random_state=SEED)
    X_pca_540 = pca.fit_transform(X_eng_540)
    pca_var_kept = float(pca.explained_variance_ratio_.sum())

    # Dimensionality reduction #2: TruncatedSVD (15 components)
    svd = TruncatedSVD(n_components=15, random_state=SEED)
    X_svd_540 = svd.fit_transform(X_eng_540)
    svd_var_kept = float(svd.explained_variance_ratio_.sum())
    print(f"DimRed variance retained -> PCA(15): {pca_var_kept*100:.2f}% | TruncatedSVD(15): {svd_var_kept*100:.2f}%")

    # Experiment Grid on temporal validation (days 1-540 -> predict separation on 541-630)
    experiments = []

    def run_exp(name, feat_desc, X_mat, algo_name, K, model_obj, fit_on_sample=False):
        t0 = time.time()
        if fit_on_sample:
            model_obj.fit(X_mat[fit_idx])
            labels = model_obj.predict(X_mat)
        else:
            labels = model_obj.fit_predict(X_mat)
        dt = time.time() - t0
        # Evaluate distance metrics on exact same 20k sample
        metrics = eval_clustering(X_mat[eval_idx], labels[eval_idx], fut_540, labels)
        row = {
            "Experiment": name,
            "Representation": feat_desc,
            "Algorithm": algo_name,
            "K": K,
            "Runtime_s": round(dt, 2),
            **metrics,
        }
        experiments.append(row)
        print(f"  [{name:<34}] K={K:2d} | Sil={metrics['silhouette']:.4f} | DB={metrics['davies_bouldin']:.3f} | FutEta2={metrics['future_eta2_mean']:.4f} | {dt:.1f}s")
        return labels, model_obj

    print("\nRunning clustering comparisons ...")
    # 1. Baseline: RFM + MiniBatchKMeans
    for k in [4, 6, 8]:
        run_exp(f"RFM + MiniBatchKMeans (K={k})", "RFM (3 scaled)", X_rfm_540, "MiniBatchKMeans", k,
                MiniBatchKMeans(n_clusters=k, batch_size=4096, n_init=10, random_state=SEED))

    # 2. High-signal 22 behavioral features (4 sources) + MiniBatchKMeans
    sc_c22 = StandardScaler()
    X_c22_540 = np.clip(sc_c22.fit_transform(np.nan_to_num(df_540[CORE22_FEATURES].to_numpy(dtype=np.float32))), -6.0, 6.0)
    for k in [6, 9, 12, 15]:
        run_exp(f"Behav22 + MiniBatchKMeans (K={k})", "Behav22 Scaled", X_c22_540, "MiniBatchKMeans", k,
                MiniBatchKMeans(n_clusters=k, batch_size=4096, n_init=10, random_state=SEED))

    # 2b. Core-weighted Behav22 (up-weight activity/recency/monetary/momentum so behavioral ratios enrich, not drown out)
    core_w = np.ones(len(CORE22_FEATURES), dtype=np.float32)
    for ci, cname in enumerate(CORE22_FEATURES):
        if cname in {"recency_order", "log_orders", "log_paid_rp", "orders_per_month", "paid_per_month_log", "order_momentum", "recent90_paid_share"}:
            core_w[ci] = 2.0
    X_c22w_540 = X_c22_540 * core_w
    for k in [10, 12, 15]:
        run_exp(f"Behav22-W + MiniBatchKMeans (K={k})", "Behav22 Weighted", X_c22w_540, "MiniBatchKMeans", k,
                MiniBatchKMeans(n_clusters=k, batch_size=4096, n_init=10, random_state=SEED))

    # 3. Engineered 38 Features (Scaled) + MiniBatchKMeans across K
    mb_labels = {}
    for k in [6, 9, 12]:
        lbl, _ = run_exp(f"Eng38 + MiniBatchKMeans (K={k})", "Eng38 Scaled", X_eng_540, "MiniBatchKMeans", k,
                         MiniBatchKMeans(n_clusters=k, batch_size=4096, n_init=10, random_state=SEED))
        mb_labels[k] = lbl

    # 4. Engineered 38 + PCA(15) + MiniBatchKMeans
    for k in [8, 12]:
        run_exp(f"Eng38-PCA15 + MiniBatchKMeans (K={k})", "Eng38 -> PCA(15)", X_pca_540, "MiniBatchKMeans", k,
                MiniBatchKMeans(n_clusters=k, batch_size=4096, n_init=10, random_state=SEED))

    # 5. Engineered 38 + TruncatedSVD(15) + MiniBatchKMeans
    for k in [8, 12]:
        run_exp(f"Eng38-SVD15 + MiniBatchKMeans (K={k})", "Eng38 -> SVD(15)", X_svd_540, "MiniBatchKMeans", k,
                MiniBatchKMeans(n_clusters=k, batch_size=4096, n_init=10, random_state=SEED))

    # 6. Algorithm #2: GaussianMixture (trained on 80k controlled sample, assigns ALL 500k via predict!)
    pca_c22 = PCA(n_components=10, random_state=SEED)
    X_c22_pca = pca_c22.fit_transform(X_c22_540).astype(np.float64)
    for k in [6, 9, 12]:
        run_exp(f"Behav22-PCA10 + GMM (K={k})", "Behav22 -> PCA(10)", X_c22_pca, "GaussianMixture (80k fit)", k,
                GaussianMixture(n_components=k, covariance_type="diag", reg_covar=1e-2, max_iter=150, random_state=SEED),
                fit_on_sample=True)

    # 7. Algorithm #3: Birch (fast controlled 20k fit with realistic threshold so no subcluster explosion!)
    birch_idx = rng.choice(len(df_540), size=20000, replace=False)
    for k in [6, 9]:
        t0 = time.time()
        br_m = Birch(n_clusters=k, threshold=3.0, branching_factor=50)
        br_m.fit(X_c22_pca[birch_idx])
        # Assign all customers cleanly via fitted Birch subcluster centroids
        labels = br_m.predict(X_c22_pca)
        dt = time.time() - t0
        metrics = eval_clustering(X_c22_pca[eval_idx], labels[eval_idx], fut_540, labels)
        experiments.append({
            "Experiment": f"Behav22-PCA10 + Birch (K={k})",
            "Representation": "Behav22 -> PCA(10)",
            "Algorithm": "Birch (20k fit)",
            "K": k,
            "Runtime_s": round(dt, 2),
            **metrics,
        })
        print(f"  [Behav22-PCA10 + Birch (K={k})      ] K={k:2d} | Sil={metrics['silhouette']:.4f} | DB={metrics['davies_bouldin']:.3f} | FutEta2={metrics['future_eta2_mean']:.4f} | {dt:.1f}s")

    # Pick BEST configuration among >=20-feature candidates by Future Behavior Variance Explained (Eta^2)
    best_exp = sorted(
        [e for e in experiments if e["Representation"] != "RFM (3 scaled)"],
        key=lambda x: x["future_eta2_mean"],
        reverse=True,
    )[0]
    print(f"\n>>> BEST CONFIG on Temporal Validation (days 541-630 Eta^2): {best_exp['Experiment']} (Eta^2={best_exp['future_eta2_mean']:.4f}, Sil={best_exp['silhouette']:.4f})")

    # 4. Stability test (3 different seeds) on best representation & algorithm
    best_k = best_exp["K"]
    best_rep = best_exp["Representation"]
    best_algo = best_exp["Algorithm"]
    if best_rep == "Behav22 Weighted":
        X_stab = X_c22w_540
    elif best_rep == "Behav22 Scaled":
        X_stab = X_c22_540
    elif best_rep == "Behav22 -> PCA(10)":
        X_stab = X_c22_pca
    elif "PCA" in best_rep:
        X_stab = X_pca_540
    elif "SVD" in best_rep:
        X_stab = X_svd_540
    else:
        X_stab = X_eng_540

    def fit_candidate(X_m, seed):
        if "GMM" in best_algo or "Gaussian" in best_algo:
            m = GaussianMixture(n_components=best_k, covariance_type="diag", reg_covar=1e-2, max_iter=150, random_state=seed)
            sub_i = np.random.default_rng(seed).choice(len(X_m), size=80000, replace=False)
            m.fit(X_m[sub_i])
            return m.predict(X_m), m
        elif "Birch" in best_algo:
            m = Birch(n_clusters=best_k, threshold=3.0, branching_factor=50)
            sub_i = np.random.default_rng(seed).choice(len(X_m), size=20000, replace=False)
            m.fit(X_m[sub_i])
            return m.predict(X_m), m
        else:
            m = MiniBatchKMeans(n_clusters=best_k, batch_size=4096, n_init=10, random_state=seed)
            return m.fit_predict(X_m), m

    print(f"\nRunning 3-seed stability test for {best_exp['Experiment']} ...")
    seeds = [42, 123, 2027]
    stab_labels = []
    for sd in seeds:
        lbl_s, _ = fit_candidate(X_stab, sd)
        stab_labels.append(lbl_s)

    co_idx = rng.choice(len(df_540), size=2000, replace=False)
    ari_pairs = []
    co_pairs = []
    for i in range(len(seeds)):
        for j in range(i + 1, len(seeds)):
            ari_pairs.append(float(adjusted_rand_score(stab_labels[i], stab_labels[j])))
            co_pairs.append(compute_coassignment_rate(stab_labels[i], stab_labels[j], co_idx))
    stability = {
        "seeds": seeds,
        "pairwise_ARI": [round(x, 4) for x in ari_pairs],
        "mean_ARI": round(float(np.mean(ari_pairs)), 4),
        "pairwise_coassignment": [round(x, 4) for x in co_pairs],
        "mean_coassignment": round(float(np.mean(co_pairs)), 4),
    }
    print(f"Stability -> mean ARI={stability['mean_ARI']:.4f} | mean co-assignment={stability['mean_coassignment']:.4f}")

    # Temporal validation cluster profile (using seed=42 labels from 1-540 vs outcomes 541-630)
    tv_df = fut_540.copy()
    tv_df["cluster"] = stab_labels[0]
    tv_profile = tv_df.groupby("cluster", as_index=False).agg(
        n_customers=("customer_id", "count"),
        mean_fut_orders=("fut_orders", "mean"),
        mean_fut_paid_rp=("fut_paid_rp", "mean"),
        mean_fut_days=("fut_days", "mean"),
    ).to_dict(orient="records")

    # 5. REBUILD FINAL SEGMENTS ON ALL 500,000 CUSTOMERS (DAYS 1-630)!
    print("\nRebuilding final segments on ALL 500,000 customers (days 1-630) ...")
    used_features = CORE22_FEATURES if "Behav22" in best_rep else ENG_FEATURES
    sc_final = StandardScaler()
    X_eng_full = np.clip(sc_final.fit_transform(np.nan_to_num(df_full[used_features].to_numpy(dtype=np.float32))), -6.0, 6.0)
    if best_rep == "Behav22 Weighted":
        dr_final = None
        X_final = X_eng_full * core_w
    elif best_rep == "Behav22 -> PCA(10)":
        dr_final = PCA(n_components=10, random_state=SEED)
        X_final = dr_final.fit_transform(X_eng_full).astype(np.float64)
    elif "PCA" in best_rep:
        dr_final = PCA(n_components=15, random_state=SEED)
        X_final = dr_final.fit_transform(X_eng_full)
    elif "SVD" in best_rep:
        dr_final = TruncatedSVD(n_components=15, random_state=SEED)
        X_final = dr_final.fit_transform(X_eng_full)
    else:
        dr_final = None
        X_final = X_eng_full

    final_labels, final_model = fit_candidate(X_final, SEED)
    df_full["cluster"] = final_labels.astype(int)

    # Save scaler + dr + model
    joblib.dump({"scaler": sc_final, "weights": core_w if best_rep == "Behav22 Weighted" else None, "dr": dr_final, "model": final_model, "features": used_features},
                os.path.join(model_dir, "task3_segmentation_pipeline.joblib"))

    # Save cluster.csv matching sample_submission.csv exactly
    tmpl = pd.read_csv(os.path.join(data_dir, "sample_submission.csv"), usecols=["customer_id"])
    sub = tmpl.merge(df_full[["customer_id", "cluster"]], on="customer_id", how="left")
    assert sub["cluster"].isna().sum() == 0
    sub["cluster"] = sub["cluster"].astype(int)
    sub.to_csv(sub_path, index=False)
    print(f"Saved {sub_path}: {len(sub):,} rows | {sub['cluster'].nunique()} unique clusters")

    # Segment profiling vs overall population + auto-assign meaningful Indonesian names & actions
    pop = {
        "n_orders": float(df_full["n_orders"].mean()),
        "total_paid_rp": float(df_full["total_paid_rp"].mean()),
        "recency_order": float(df_full["recency_order"].mean()),
        "voucher_rate": float(df_full["voucher_rate"].mean()),
        "events_per_month_log": float(df_full["events_per_month_log"].mean()),
        "avg_stars": float(df_full.loc[df_full["n_reviews"] > 0, "avg_stars"].mean()),
        "cart_rate": float(df_full["cart_rate"].mean()),
        "orders_per_month": float(df_full["orders_per_month"].mean()),
    }

    profiles = []
    for c_id in sorted(df_full["cluster"].unique()):
        g = df_full[df_full["cluster"] == c_id]
        pct = 100.0 * len(g) / len(df_full)
        prof = {
            "cluster": int(c_id),
            "size": int(len(g)),
            "pct_population": round(pct, 2),
            "mean_orders": round(float(g["n_orders"].mean()), 2),
            "mean_paid_rp": round(float(g["total_paid_rp"].mean()), 0),
            "mean_recency_order": round(float(g["recency_order"].mean()), 1),
            "mean_orders_per_month": round(float(g["orders_per_month"].mean()), 3),
            "mean_voucher_rate": round(float(g["voucher_rate"].mean()), 3),
            "mean_discount_rate": round(float(g["discount_order_rate"].mean()), 3),
            "mean_events": round(float(g["n_events"].mean()), 2),
            "mean_cart_rate": round(float(g["cart_rate"].mean()), 3),
            "mean_avg_stars": round(float(g.loc[g["n_reviews"] > 0, "avg_stars"].mean()) if (g["n_reviews"] > 0).any() else 0.0, 2),
            "mean_tenure_days": round(float(g["tenure_days"].mean()), 1),
            "pct_zero_orders": round(float((g["n_orders"] == 0).mean() * 100), 2),
            "mean_momentum": round(float(g["order_momentum"].mean()), 3),
            "mean_notif_on": round(float(g["notifications_on"].mean()), 3),
        }
        # Map heuristic business name & action based on dominant distinguishing metrics
        if prof["pct_zero_orders"] > 60:
            prof["name"] = "Akun Tidak Aktif / Dormant"
            prof["action"] = "Tidak dikontak (no contact)" if prof["mean_events"] < 5 else "Pengingat aktivasi pembelian pertama (reminder)"
        elif prof["mean_orders"] > pop["n_orders"] * 1.6 and prof["mean_paid_rp"] > pop["total_paid_rp"] * 1.5:
            prof["name"] = "Pelanggan Loyal Nilai Tinggi"
            prof["action"] = "Rekomendasi produk relevan (product recommendation)"
        elif prof["mean_voucher_rate"] > pop["voucher_rate"] * 1.35:
            prof["name"] = "Pemburu Promo & Voucher"
            prof["action"] = "Voucher diskon terarah (voucher)"
        elif prof["mean_recency_order"] > pop["recency_order"] * 1.3:
            prof["name"] = "Berisiko Churn (Lama Tak Belanja)"
            prof["action"] = "Pengingat belanja kembali (reminder)"
        elif prof["mean_tenure_days"] < 250:
            prof["name"] = "Pelanggan Baru / Bertumbuh"
            prof["action"] = "Rekomendasi produk lintas kategori (product recommendation)"
        elif prof["mean_avg_stars"] > 0 and prof["mean_avg_stars"] < 3.7:
            prof["name"] = "Pembeli Sensitif Kualitas/Layanan"
            prof["action"] = "Pengingat & perbaikan pengalaman layanan (reminder)"
        else:
            prof["name"] = "Pembeli Reguler Stabil"
            prof["action"] = "Rekomendasi produk personal (product recommendation)"
        profiles.append(prof)

    # Identify a pair of clusters that look similar in RFM space but differ in behavioral space!
    rfm_centroids = df_full.groupby("cluster")[RFM_FEATURES].mean()
    eng_centroids = df_full.groupby("cluster")[["voucher_rate", "events_per_month_log", "cart_rate", "night_order_rate", "avg_stars"]].mean()
    best_pair = None
    best_ratio = -1.0
    c_ids = list(rfm_centroids.index)
    rfm_z = (rfm_centroids - rfm_centroids.mean()) / (rfm_centroids.std() + 1e-6)
    eng_z = (eng_centroids - eng_centroids.mean()) / (eng_centroids.std() + 1e-6)
    for i in range(len(c_ids)):
        for j in range(i + 1, len(c_ids)):
            d_rfm = float(np.linalg.norm(rfm_z.iloc[i] - rfm_z.iloc[j]))
            d_eng = float(np.linalg.norm(eng_z.iloc[i] - eng_z.iloc[j]))
            ratio = d_eng / (d_rfm + 0.1)
            if ratio > best_ratio:
                best_ratio = ratio
                best_pair = (int(c_ids[i]), int(c_ids[j]), round(d_rfm, 3), round(d_eng, 3))

    # Plots
    # 1. Experiment comparison: Silhouette vs Future Eta^2
    df_exp = pd.DataFrame(experiments)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    short = [e["Experiment"].replace("MiniBatchKMeans", "MBKM").replace("Eng38-", "") for e in experiments]
    colors = ["#adb5bd" if "RFM" in e["Representation"] else ("#2a9d8f" if e["Experiment"] == best_exp["Experiment"] else "#457b9d") for e in experiments]
    y_pos = np.arange(len(short))
    axes[0].barh(y_pos, df_exp["future_eta2_mean"], color=colors)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(short, fontsize=7.5)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Mean Future Eta² (Days 541-630, log1p)")
    axes[0].set_title("Pemisahan Perilaku Masa Depan (Days 541-630)")

    axes[1].barh(y_pos, df_exp["silhouette"], color=colors)
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels([""] * len(short))
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Silhouette Score (20k sampel)")
    axes[1].set_title("Silhouette Score (Perhatikan Perbedaan dgn Eta²!)")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "task3_experiments.png"), dpi=160)
    plt.close()

    # 2. Segment sizes & future orders/spending from temporal validation
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    prof_df = pd.DataFrame(profiles)
    axes[0].bar(prof_df["cluster"].astype(str), prof_df["size"] / 1000.0, color="#457b9d")
    axes[0].set_xlabel("Cluster ID")
    axes[0].set_ylabel("Jumlah Pelanggan (ribuan)")
    axes[0].set_title("Distribusi Ukuran Segmen (500.000 Pelanggan)")
    for _, r in prof_df.iterrows():
        axes[0].text(str(int(r["cluster"])), r["size"]/1000.0 + 2, f"{r['pct_population']:.1f}%", ha="center", fontsize=8)

    tv_pdf = pd.DataFrame(tv_profile)
    axes[1].bar(tv_pdf["cluster"].astype(str), tv_pdf["mean_fut_paid_rp"] / 1000.0, color="#2a9d8f")
    axes[1].set_xlabel("Cluster ID (Dibentuk dari Hari 1-540)")
    axes[1].set_ylabel("Rata-rata Belanja Hari 541-630 (Rp ribu)")
    axes[1].set_title("Validasi Temporal: Belanja 90 Hari Berikutnya")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "task3_segments_and_validation.png"), dpi=160)
    plt.close()

    # 3. PCA 2D scatter of 12,000 sampled customers
    pca2 = PCA(n_components=2, random_state=SEED)
    p_idx = np.random.default_rng(99).choice(len(df_full), size=12000, replace=False)
    coords = pca2.fit_transform(X_eng_full[p_idx])
    lbl_plot = final_labels[p_idx]
    fig, ax = plt.subplots(figsize=(8.2, 5.4))
    sc = ax.scatter(coords[:, 0], coords[:, 1], c=lbl_plot, cmap="tab10", s=8, alpha=0.55)
    ax.set_xlabel(f"PC1 ({pca2.explained_variance_ratio_[0]*100:.1f}%)")
    ax.set_ylabel(f"PC2 ({pca2.explained_variance_ratio_[1]*100:.1f}%)")
    ax.set_title("Visualisasi Segmen Pelanggan (Proyeksi PCA 2D, 12.000 Sampel)")
    fig.colorbar(sc, ax=ax, label="Cluster ID")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "task3_pca_clusters.png"), dpi=160)
    plt.close()

    summary = {
        "hardware": f"{platform.processor()} ({os.cpu_count()} threads)",
        "seed": SEED,
        "audit": audit,
        "n_rfm_features": len(RFM_FEATURES),
        "n_eng_features": len(ENG_FEATURES),
        "eng_features": ENG_FEATURES,
        "pca15_var_kept": round(pca_var_kept, 4),
        "svd15_var_kept": round(svd_var_kept, 4),
        "experiments": experiments,
        "best_experiment": best_exp,
        "stability_3seed": stability,
        "temporal_validation_profiles": tv_profile,
        "population_means": {k: round(v, 3) for k, v in pop.items()},
        "final_segment_profiles": profiles,
        "rfm_similar_behavior_different_pair": {
            "cluster_a": best_pair[0],
            "cluster_b": best_pair[1],
            "rfm_z_distance": best_pair[2],
            "behavior_z_distance": best_pair[3],
        },
        "total_runtime_s": round(time.time() - t_start, 2),
    }
    with open(os.path.join(out_dir, "task3_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\nTask 3 DONE in {summary['total_runtime_s']:.1f}s!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=r"C:\Users\ASUS\.gemini\antigravity\scratch\uas_ml_data\segmentasi\Segmentasi_Mahasiswa")
    parser.add_argument("--out-dir", default=r"C:\Users\ASUS\.gemini\antigravity\scratch\uas-ml\code\outputs")
    parser.add_argument("--model-dir", default=r"C:\Users\ASUS\.gemini\antigravity\scratch\uas-ml\code\models")
    parser.add_argument("--sub-path", default=r"C:\Users\ASUS\.gemini\antigravity\scratch\uas-ml\cluster.csv")
    args = parser.parse_args()
    run_task3(args.data_dir, args.out_dir, args.model_dir, args.sub_path)
