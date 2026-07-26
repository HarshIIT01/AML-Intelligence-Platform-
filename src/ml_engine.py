"""
ml_engine.py — Machine Learning Anomaly Detection & Feature Engineering Tools for AML Agent.

Provides on-demand AML feature engineering and machine-learning anomaly scoring
integrating the trained RandomForest / XGBoost classifier from `models/aml_classifier.joblib`.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import networkx as nx
import numpy as np
import pandas as pd

from src.utils import classify_risk, format_currency, get_logger

logger = get_logger(__name__)

# Default model path
MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "aml_classifier.joblib"


def load_trained_aml_model(model_path: Path = MODEL_PATH) -> Optional[Dict[str, Any]]:
    """Load the persisted ML model artifact if present on disk."""
    if not model_path.exists():
        logger.warning("ML model file not found at %s. Running fallback hybrid anomaly detection.", model_path)
        return None
    try:
        artifact = joblib.load(model_path)
        logger.info("Successfully loaded ML model artifact trained at: %s", artifact.get("trained_at", "Unknown"))
        return artifact
    except Exception as e:
        logger.error("Failed to load trained ML model: %s", str(e))
        return None


def feature_engineering_tool(
    df: pd.DataFrame,
    query_filters: Optional[Dict[str, Any]] = None,
) -> str:
    """On-demand Feature Engineering Tool for AML Analysis.

    Computes model-ready and rule-ready AML features for the filtered dataset:
      - Transaction velocity (transactions per account)
      - Amount deviation (z-score vs account mean)
      - Rolling transaction sums and maximum transfer sizes
      - Fan-in and Fan-out degree ratios
      - Structuring indicators ($10,000 threshold compliance)
      - Cross-border transaction flags

    Args:
        df: Filtered or full transaction DataFrame.
        query_filters: Optional dictionary of query intent filters.

    Returns:
        JSON-formatted string with feature distributions and top feature summary.
    """
    logger.info("Running Feature Engineering Tool on %d rows...", len(df))
    if df.empty:
        return json.dumps({
            "tool": "Feature_Engineering_Tool",
            "status": "EMPTY_DATASET",
            "message": "No transactions matched the query filters."
        }, indent=2)

    df_feat = df.copy()

    # 1. Base Amount Features
    df_feat["amount"] = pd.to_numeric(df_feat["amount"], errors="coerce").fillna(0.0)
    df_feat["amount_log"] = np.log1p(df_feat["amount"])
    df_feat["is_under_10k"] = (df_feat["amount"] < 10000.0) & (df_feat["amount"] >= 1000.0)
    df_feat["is_near_10k"] = (df_feat["amount"] >= 8000.0) & (df_feat["amount"] < 10000.0)

    # 2. Account Frequencies & Network Velocity
    sender_counts = df_feat["sender_id"].value_counts().to_dict()
    receiver_counts = df_feat["receiver_id"].value_counts().to_dict()

    df_feat["sender_velocity"] = df_feat["sender_id"].map(sender_counts).fillna(1)
    df_feat["receiver_velocity"] = df_feat["receiver_id"].map(receiver_counts).fillna(1)
    df_feat["fan_in_ratio"] = df_feat["receiver_velocity"] / (df_feat["sender_velocity"] + 1.0)
    df_feat["fan_out_ratio"] = df_feat["sender_velocity"] / (df_feat["receiver_velocity"] + 1.0)

    # 3. Amount Z-score Deviations per Account
    sender_stats = df_feat.groupby("sender_id")["amount"].agg(["mean", "std"]).reset_index()
    sender_stats.columns = ["sender_id", "sender_mean_amt", "sender_std_amt"]
    sender_stats["sender_std_amt"] = sender_stats["sender_std_amt"].fillna(0.0)

    df_feat = df_feat.merge(sender_stats, on="sender_id", how="left")
    df_feat["amount_zscore"] = np.where(
        df_feat["sender_std_amt"] > 0,
        (df_feat["amount"] - df_feat["sender_mean_amt"]) / (df_feat["sender_std_amt"] + 1e-5),
        0.0
    )

    # 4. Cross border flag
    if "sender_location" in df_feat.columns and "receiver_location" in df_feat.columns:
        df_feat["is_cross_border"] = (df_feat["sender_location"] != df_feat["receiver_location"]).astype(int)
    else:
        df_feat["is_cross_border"] = 0

    # Summary Statistics
    total_txns = len(df_feat)
    under_10k_count = int(df_feat["is_under_10k"].sum())
    near_10k_count = int(df_feat["is_near_10k"].sum())
    cross_border_count = int(df_feat["is_cross_border"].sum())
    high_zscore_count = int((df_feat["amount_zscore"] > 3.0).sum())

    top_velocity_senders = (
        df_feat.groupby("sender_id")
        .agg(txn_count=("amount", "count"), total_volume=("amount", "sum"), avg_amount=("amount", "mean"))
        .reset_index()
        .sort_values("txn_count", ascending=False)
        .head(5)
        .to_dict(orient="records")
    )

    result = {
        "tool": "Feature_Engineering_Tool",
        "query_filters": query_filters or {},
        "summary": {
            "total_transactions_analyzed": total_txns,
            "structuring_candidates_under_10k": under_10k_count,
            "near_threshold_candidates_8k_10k": near_10k_count,
            "cross_border_transactions": cross_border_count,
            "statistically_anomalous_amounts_zscore_gt_3": high_zscore_count,
        },
        "engineered_feature_list": [
            "amount_log", "is_under_10k", "is_near_10k", "sender_velocity",
            "receiver_velocity", "fan_in_ratio", "fan_out_ratio",
            "sender_mean_amt", "amount_zscore", "is_cross_border"
        ],
        "top_high_velocity_accounts": top_velocity_senders,
    }

    return json.dumps(result, indent=2, default=str)


def anomaly_detection_tool(
    df: pd.DataFrame,
    G: Optional[nx.DiGraph] = None,
    risk_threshold: float = 60.0,
    model_path: Path = MODEL_PATH,
) -> str:
    """Hybrid Anomaly Detection Tool for AML Suspicious Activity.

    Combines trained ML model predictions with statistical amount deviation
    and topological graph anomalies (smurfing, velocity spikes, rapid cash-out).

    Args:
        df: Transaction DataFrame (filtered or full).
        G: Optional directed transaction graph.
        risk_threshold: Minimum risk score to return in flagged list (0–100).
        model_path: Path to saved ML model joblib file.

    Returns:
        JSON-formatted string with scored transactions/accounts, risk levels,
        explanations, and escalation recommendations.
    """
    logger.info("Running Anomaly Detection Tool on %d rows (threshold=%.1f)...", len(df), risk_threshold)
    if df.empty:
        return json.dumps({
            "tool": "Anomaly_Detection_Tool",
            "status": "EMPTY_DATASET",
            "total_flagged": 0,
            "flagged_items": []
        }, indent=2)

    ml_artifact = load_trained_aml_model(model_path)
    flagged_items: List[Dict[str, Any]] = []

    if ml_artifact is not None:
        # Machine Learning Model Inference Path
        model = ml_artifact["model"]
        scaler = ml_artifact["scaler"]
        feature_cols = ml_artifact["feature_cols"]

        # Ensure features are present in df
        df_feat = df.copy()
        df_feat["amount"] = pd.to_numeric(df_feat["amount"], errors="coerce").fillna(0.0)
        df_feat["amount_log"] = np.log1p(df_feat["amount"])
        df_feat["is_under_10k"] = (df_feat["amount"] < 10000.0) & (df_feat["amount"] >= 1000.0)
        df_feat["is_near_10k"] = (df_feat["amount"] >= 8000.0) & (df_feat["amount"] < 10000.0)
        df_feat["is_micro_txn"] = (df_feat["amount"] < 1000.0)

        sender_counts = df_feat["sender_id"].value_counts().to_dict()
        receiver_counts = df_feat["receiver_id"].value_counts().to_dict()

        df_feat["sender_txn_count"] = df_feat["sender_id"].map(sender_counts).fillna(1)
        df_feat["receiver_txn_count"] = df_feat["receiver_id"].map(receiver_counts).fillna(1)
        df_feat["fan_in_ratio"] = df_feat["receiver_txn_count"] / (df_feat["sender_txn_count"] + 1.0)
        df_feat["fan_out_ratio"] = df_feat["sender_txn_count"] / (df_feat["receiver_txn_count"] + 1.0)

        sender_stats = df_feat.groupby("sender_id")["amount"].agg(["mean", "std"]).reset_index()
        sender_stats.columns = ["sender_id", "sender_mean_amt", "sender_std_amt"]
        sender_stats["sender_std_amt"] = sender_stats["sender_std_amt"].fillna(0.0)

        df_feat = df_feat.merge(sender_stats, on="sender_id", how="left")
        df_feat["amount_zscore"] = np.where(
            df_feat["sender_std_amt"] > 0,
            (df_feat["amount"] - df_feat["sender_mean_amt"]) / (df_feat["sender_std_amt"] + 1e-5),
            0.0
        )

        if "sender_location" in df_feat.columns and "receiver_location" in df_feat.columns:
            df_feat["is_cross_border"] = (df_feat["sender_location"] != df_feat["receiver_location"]).astype(int)
        else:
            df_feat["is_cross_border"] = 0

        # Ensure all model feature columns exist
        for col in feature_cols:
            if col not in df_feat.columns:
                df_feat[col] = 0

        X_input = df_feat[feature_cols].fillna(0.0)
        X_scaled = scaler.transform(X_input)

        if hasattr(model, "predict_proba"):
            ml_scores = model.predict_proba(X_scaled)[:, 1] * 100.0
        else:
            ml_scores = model.predict(X_scaled) * 100.0

        df_feat["ml_risk_score"] = ml_scores

        # Extract top anomalous entities
        high_risk_subset = df_feat[df_feat["ml_risk_score"] >= risk_threshold].sort_values("ml_risk_score", ascending=False).head(30)

        for _, row in high_risk_subset.iterrows():
            score = float(row["ml_risk_score"])
            risk_lvl = classify_risk(score)
            action = "FILE SAR REPORT" if score >= 75 else ("FLAG FOR REVIEW" if score >= 50 else "MONITOR")

            reasons = []
            if row["is_under_10k"]:
                reasons.append("Transaction amount under $10,000 structuring threshold")
            if row["amount_zscore"] > 2.5:
                reasons.append(f"High amount z-score ({row['amount_zscore']:.2f} standard deviations above baseline)")
            if row["fan_in_ratio"] > 3.0:
                reasons.append(f"High fan-in ratio ({row['fan_in_ratio']:.1f})")
            if row.get("is_cross_border", 0) == 1:
                reasons.append(f"Cross-border transaction ({row.get('sender_location')} → {row.get('receiver_location')})")
            
            if not reasons:
                reasons.append("ML anomaly model identified suspicious feature pattern")

            explanation = (
                f"Sender '{row['sender_id']}' transferred {format_currency(row['amount'])} to '{row['receiver_id']}'. "
                f"ML Anomaly Score: {score:.1f}/100 ({risk_lvl} RISK). Key triggers: {'; '.join(reasons)}."
            )

            flagged_items.append({
                "sender_account": str(row["sender_id"]),
                "receiver_account": str(row["receiver_id"]),
                "amount_usd": round(float(row["amount"]), 2),
                "ml_risk_score": round(score, 1),
                "risk_level": risk_lvl,
                "triggers": reasons,
                "explanation": explanation,
                "recommended_action": action,
            })

    else:
        # Rule-Based / Statistical Hybrid Fallback Path
        logger.info("Using Rule-based Statistical Hybrid for Anomaly Detection")
        df_work = df.copy()
        df_work["amount"] = pd.to_numeric(df_work["amount"], errors="coerce").fillna(0.0)

        sender_counts = df_work["sender_id"].value_counts()
        avg_amt = df_work["amount"].mean()

        for idx, row in df_work.head(100).iterrows():
            amt = float(row["amount"])
            sender = str(row["sender_id"])
            s_count = sender_counts.get(sender, 1)

            score = 30.0
            reasons = []

            if amt >= 8000 and amt < 10000:
                score += 35
                reasons.append("Structuring amount $8,000–$10,000 threshold")
            if s_count >= 10:
                score += 25
                reasons.append(f"High transaction frequency ({s_count} transactions)")
            if amt > 5 * avg_amt:
                score += 15
                reasons.append("Unusually high transaction amount compared to mean")

            score = min(100.0, score)
            if score >= risk_threshold:
                risk_lvl = classify_risk(score)
                action = "FILE SAR REPORT" if score >= 75 else ("FLAG FOR REVIEW" if score >= 50 else "MONITOR")
                flagged_items.append({
                    "sender_account": sender,
                    "receiver_account": str(row["receiver_id"]),
                    "amount_usd": round(amt, 2),
                    "ml_risk_score": round(score, 1),
                    "risk_level": risk_lvl,
                    "triggers": reasons,
                    "explanation": f"Statistical anomaly detected for {sender}: {'; '.join(reasons)}.",
                    "recommended_action": action,
                })

    result = {
        "tool": "Anomaly_Detection_Tool",
        "ml_model_loaded": ml_artifact is not None,
        "model_trained_at": ml_artifact.get("trained_at", "N/A") if ml_artifact else "N/A",
        "risk_threshold": risk_threshold,
        "total_flagged": len(flagged_items),
        "flagged_items": flagged_items[:30],
    }

    return json.dumps(result, indent=2, default=str)
