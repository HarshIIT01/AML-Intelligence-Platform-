"""
train_model.py — Final Machine Learning Model Training Script for AML Suspicious Activity Detection.

This script loads transaction data from `data/SAML-D.csv` (or IBM synthetic datasets),
performs feature engineering (velocity, structuring indicators, amount deviations, cross-border indicators),
trains an ensemble ML classifier (RandomForest / GradientBoosting) to detect money laundering,
evaluates performance (F1-score, ROC-AUC, Precision, Recall), and persists the trained artifact
to `models/aml_classifier.joblib`.
"""

import os
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import classification_report, f1_score, precision_score, recall_score, roc_auc_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib

# Add current working directory to path
BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from src.utils import get_logger

logger = get_logger("train_model")


def load_dataset(data_path: Path, max_rows: int = 300000) -> pd.DataFrame:
    """Load transaction dataset from CSV."""
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset file not found at: {data_path}")

    logger.info(f"Loading dataset from {data_path} (sampling up to {max_rows:,} rows)...")
    
    # Read CSV
    df = pd.read_csv(data_path, nrows=max_rows, low_memory=False)
    logger.info(f"Loaded {len(df):,} transactions. Columns: {list(df.columns)}")
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extract AML engineered features from raw transaction data.

    Features generated:
    1. Transaction amount log transformation & structuring thresholds ($10,000 rule)
    2. Account transaction velocity & frequencies (sender and receiver)
    3. Amount deviation (z-score vs sender average)
    4. Fan-in / Fan-out network activity ratios
    5. Cross-border transaction indicators
    6. Payment type categorical encodings
    """
    logger.info("Performing AML feature engineering...")
    df_feat = df.copy()

    # Standardize column names based on dataset format
    if "Sender_account" in df_feat.columns:
        sender_col = "Sender_account"
        receiver_col = "Receiver_account"
        amount_col = "Amount"
        target_col = "Is_laundering"
        pay_type_col = "Payment_type"
        sender_loc_col = "Sender_bank_location"
        receiver_loc_col = "Receiver_bank_location"
    else:
        # IBM format fallback
        sender_col = "Account"
        receiver_col = "Account.1" if "Account.1" in df_feat.columns else "Account"
        amount_col = "Amount Paid"
        target_col = "Is_laundering" if "Is_laundering" in df_feat.columns else "Is Laundering"
        pay_type_col = "Payment Format"
        sender_loc_col = None
        receiver_loc_col = None

    # 1. Base Amount Features
    df_feat["amount"] = pd.to_numeric(df_feat[amount_col], errors="coerce").fillna(0.0)
    df_feat["amount_log"] = np.log1p(df_feat["amount"])
    
    # Structuring flags (e.g. transactions under $10,000 threshold)
    df_feat["is_under_10k"] = (df_feat["amount"] < 10000.0) & (df_feat["amount"] >= 1000.0)
    df_feat["is_near_10k"] = (df_feat["amount"] >= 8000.0) & (df_feat["amount"] < 10000.0)
    df_feat["is_micro_txn"] = (df_feat["amount"] < 1000.0)

    # 2. Velocity & Frequency Features
    sender_counts = df_feat[sender_col].value_counts().to_dict()
    receiver_counts = df_feat[receiver_col].value_counts().to_dict()

    df_feat["sender_txn_count"] = df_feat[sender_col].map(sender_counts).fillna(1)
    df_feat["receiver_txn_count"] = df_feat[receiver_col].map(receiver_counts).fillna(1)
    
    # Fan-in / Fan-out Ratios
    df_feat["fan_in_ratio"] = df_feat["receiver_txn_count"] / (df_feat["sender_txn_count"] + 1.0)
    df_feat["fan_out_ratio"] = df_feat["sender_txn_count"] / (df_feat["receiver_txn_count"] + 1.0)

    # 3. Sender Amount Deviations
    sender_stats = df_feat.groupby(sender_col)["amount"].agg(["mean", "std"]).reset_index()
    sender_stats.columns = [sender_col, "sender_mean_amt", "sender_std_amt"]
    sender_stats["sender_std_amt"] = sender_stats["sender_std_amt"].fillna(0.0)

    df_feat = df_feat.merge(sender_stats, on=sender_col, how="left")
    df_feat["amount_zscore"] = np.where(
        df_feat["sender_std_amt"] > 0,
        (df_feat["amount"] - df_feat["sender_mean_amt"]) / (df_feat["sender_std_amt"] + 1e-5),
        0.0
    )

    # 4. Cross-Border Indicator
    if sender_loc_col and receiver_loc_col and sender_loc_col in df_feat.columns and receiver_loc_col in df_feat.columns:
        df_feat["is_cross_border"] = (df_feat[sender_loc_col] != df_feat[receiver_loc_col]).astype(int)
    else:
        df_feat["is_cross_border"] = 0

    # 5. Payment Type One-Hot / Label Encoding
    if pay_type_col in df_feat.columns:
        pay_types = pd.get_dummies(df_feat[pay_type_col], prefix="pay_type", dtype=int)
        df_feat = pd.concat([df_feat, pay_types], axis=1)

    # Label target
    df_feat["target"] = pd.to_numeric(df_feat[target_col], errors="coerce").fillna(0).astype(int)

    return df_feat


def train_aml_model(df_feat: pd.DataFrame, model_output_path: Path):
    """Train machine learning model on AML features."""
    feature_cols = [
        "amount", "amount_log", "is_under_10k", "is_near_10k", "is_micro_txn",
        "sender_txn_count", "receiver_txn_count", "fan_in_ratio", "fan_out_ratio",
        "sender_mean_amt", "amount_zscore", "is_cross_border"
    ]
    # Add dummy payment type columns if created
    pay_cols = [c for c in df_feat.columns if c.startswith("pay_type_")]
    feature_cols.extend(pay_cols)

    logger.info(f"Training ML model using {len(feature_cols)} features: {feature_cols}")

    X = df_feat[feature_cols].fillna(0.0)
    y = df_feat["target"]

    pos_count = y.sum()
    neg_count = len(y) - pos_count
    logger.info(f"Target distribution: Positive (Laundering)={pos_count:,}, Negative={neg_count:,}")

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y if pos_count > 10 else None
    )

    # Feature Scaler
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Train Random Forest Classifier with balanced class weight
    logger.info("Fitting Random Forest Ensemble Classifier...")
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=12,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
    start_t = time.time()
    model.fit(X_train_scaled, y_train)
    train_time = time.time() - start_t
    logger.info(f"Model training completed in {train_time:.2f} seconds.")

    # Evaluate Model
    y_pred = model.predict(X_test_scaled)
    y_proba = model.predict_proba(X_test_scaled)[:, 1] if hasattr(model, "predict_proba") else y_pred

    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    roc_auc = roc_auc_score(y_test, y_proba) if len(np.unique(y_test)) > 1 else 0.5
    cm = confusion_matrix(y_test, y_pred)

    logger.info("=== Model Performance Evaluation ===")
    logger.info(f"Precision : {prec:.4f}")
    logger.info(f"Recall    : {rec:.4f}")
    logger.info(f"F1-Score  : {f1:.4f}")
    logger.info(f"ROC-AUC   : {roc_auc:.4f}")
    logger.info(f"Confusion Matrix:\n{cm}")

    # Feature Importance Analysis
    importances = dict(zip(feature_cols, model.feature_importances_))
    sorted_imp = sorted(importances.items(), key=lambda x: x[1], reverse=True)
    logger.info("Top Feature Importances:")
    for feat, imp in sorted_imp[:10]:
        logger.info(f"  - {feat}: {imp:.4f}")

    # Save artifact
    model_output_path.parent.mkdir(parents=True, exist_ok=True)
    artifact = {
        "model": model,
        "scaler": scaler,
        "feature_cols": feature_cols,
        "metrics": {
            "precision": float(prec),
            "recall": float(rec),
            "f1_score": float(f1),
            "roc_auc": float(roc_auc),
            "train_time_sec": round(train_time, 2)
        },
        "feature_importances": importances,
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S")
    }

    joblib.dump(artifact, model_output_path)
    logger.info(f"Saved trained model artifact to: {model_output_path}")
    return artifact


def main():
    data_dir = BASE_DIR / "data"
    saml_file = data_dir / "SAML-D.csv"
    model_path = BASE_DIR / "models" / "aml_classifier.joblib"

    if not saml_file.exists():
        logger.warning(f"SAML-D.csv not found at {saml_file}. Looking for fallback dataset...")
        # Check archive (2) fallback
        archive_file = BASE_DIR / "archive (2)" / "HI-Small_Trans.csv"
        if archive_file.exists():
            saml_file = archive_file

    df = load_dataset(saml_file, max_rows=250000)
    df_feat = engineer_features(df)
    train_aml_model(df_feat, model_path)
    print("SUCCESS: AML Machine Learning model trained and saved successfully!")


if __name__ == "__main__":
    main()
