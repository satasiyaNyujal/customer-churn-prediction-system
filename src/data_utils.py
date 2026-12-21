"""Data loading, cleaning, schema definitions, and feature engineering helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "telco_churn.csv"
MODELS_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODELS_DIR / "best_model.joblib"
METRICS_PATH = MODELS_DIR / "metrics.json"

ID_COL = "customerID"
TARGET_COL = "Churn"

NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]

BINARY_NUMERIC_FEATURES = ["SeniorCitizen"]

CATEGORICAL_FEATURES = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

RAW_FEATURE_COLUMNS = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
]

SERVICE_ADDON_COLUMNS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

DERIVED_NUMERIC_FEATURES = ["num_addons", "charge_ratio"]

ALL_NUMERIC_FEATURES = NUMERIC_FEATURES + BINARY_NUMERIC_FEATURES + DERIVED_NUMERIC_FEATURES

TENURE_BINS = [-1, 6, 12, 24, 48, 72]
TENURE_LABELS = ["0–6 mo", "7–12 mo", "13–24 mo", "25–48 mo", "49–72 mo"]

FEATURE_DISPLAY_NAMES = {
    "tenure": "Tenure (months)",
    "MonthlyCharges": "Monthly Charges ($)",
    "TotalCharges": "Total Charges ($)",
    "SeniorCitizen": "Senior Citizen",
    "num_addons": "Active Add-on Services",
    "charge_ratio": "Total / Expected Charge Ratio",
    "gender": "Gender",
    "Partner": "Has Partner",
    "Dependents": "Has Dependents",
    "PhoneService": "Phone Service",
    "MultipleLines": "Multiple Lines",
    "InternetService": "Internet Service",
    "OnlineSecurity": "Online Security",
    "OnlineBackup": "Online Backup",
    "DeviceProtection": "Device Protection",
    "TechSupport": "Tech Support",
    "StreamingTV": "Streaming TV",
    "StreamingMovies": "Streaming Movies",
    "Contract": "Contract Type",
    "PaperlessBilling": "Paperless Billing",
    "PaymentMethod": "Payment Method",
}


def load_raw_data(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the raw CSV file without modifying TotalCharges blanks."""
    return pd.read_csv(path)


def clean_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, int]:
    """Clean raw feature columns and return (cleaned_df, imputed_total_charges_count)."""
    out = df.copy()

    # Standardize SeniorCitizen to integer 0/1
    if "SeniorCitizen" in out.columns:
        out["SeniorCitizen"] = (
            out["SeniorCitizen"]
            .replace({"Yes": 1, "No": 0, True: 1, False: 0})
        )
        out["SeniorCitizen"] = pd.to_numeric(out["SeniorCitizen"], errors="coerce").fillna(0).astype(int)

    # Numeric coercions
    out["tenure"] = pd.to_numeric(out["tenure"], errors="coerce").fillna(0).astype(float)
    out["MonthlyCharges"] = pd.to_numeric(out["MonthlyCharges"], errors="coerce").fillna(0.0).astype(float)

    total_numeric = pd.to_numeric(out["TotalCharges"], errors="coerce")
    imputed_count = int(total_numeric.isna().sum())
    # For tenure == 0 blank TotalCharges records, expected total charge is 0.0; otherwise tenure * MonthlyCharges
    fallback = np.where(out["tenure"] == 0, 0.0, out["tenure"] * out["MonthlyCharges"])
    out["TotalCharges"] = total_numeric.fillna(pd.Series(fallback, index=out.index)).astype(float)

    # Clean whitespace in string categoricals
    for col in CATEGORICAL_FEATURES:
        if col in out.columns:
            out[col] = out[col].astype(str).str.strip()

    # Consistency enforcement for dependent service columns
    if "PhoneService" in out.columns and "MultipleLines" in out.columns:
        out.loc[out["PhoneService"] == "No", "MultipleLines"] = "No phone service"
    if "InternetService" in out.columns:
        no_net = out["InternetService"] == "No"
        for col in SERVICE_ADDON_COLUMNS:
            if col in out.columns:
                out.loc[no_net, col] = "No internet service"

    return out, imputed_count


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add compact, interpretable domain features prior to model inference."""
    out = df.copy()
    addon_flags = [(out[col] == "Yes").astype(int) for col in SERVICE_ADDON_COLUMNS if col in out.columns]
    out["num_addons"] = np.sum(addon_flags, axis=0) if addon_flags else 0
    expected_total = out["tenure"] * out["MonthlyCharges"]
    out["charge_ratio"] = np.where(
        expected_total > 0,
        np.clip(out["TotalCharges"] / expected_total, 0.0, 2.0),
        1.0,
    )
    return out


def load_clean_data(path: Path = DATA_PATH) -> Tuple[pd.DataFrame, int]:
    """Load dataset, clean features, add EDA helper columns, and return (df, imputed_count)."""
    raw = load_raw_data(path)
    cleaned, imputed_count = clean_features(raw)
    cleaned[TARGET_COL] = cleaned[TARGET_COL].astype(str).str.strip()
    cleaned["ChurnBinary"] = (cleaned[TARGET_COL] == "Yes").astype(int)
    cleaned["SeniorLabel"] = cleaned["SeniorCitizen"].map({0: "No", 1: "Yes"})
    cleaned["TenureCohort"] = pd.cut(
        cleaned["tenure"], bins=TENURE_BINS, labels=TENURE_LABELS
    ).astype(str)
    cleaned = add_derived_features(cleaned)
    return cleaned, imputed_count


def prepare_model_input(df: pd.DataFrame) -> pd.DataFrame:
    """Validate, clean, and return the exact column frame expected by the sklearn pipeline."""
    missing = [col for col in RAW_FEATURE_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")
    cleaned, _ = clean_features(df[RAW_FEATURE_COLUMNS])
    enriched = add_derived_features(cleaned)
    return enriched[ALL_NUMERIC_FEATURES + CATEGORICAL_FEATURES]


def risk_tier(probability: float) -> str:
    """Map churn probability to a business risk tier."""
    if probability >= 0.60:
        return "High"
    if probability >= 0.30:
        return "Medium"
    return "Low"


def generate_recommendations(row: dict, probability: float) -> list[tuple[str, str]]:
    """Return prioritized, customer-specific retention actions as (title, description) tuples."""
    actions: list[tuple[str, str]] = []

    if row.get("Contract") == "Month-to-month":
        actions.append(
            (
                "Incentivize Annual Contract Upgrade",
                "Offer a 10–15% loyalty discount or waived fee to move from month-to-month to a 1-year or 2-year plan.",
            )
        )
    if row.get("PaymentMethod") == "Electronic check":
        actions.append(
            (
                "Encourage Automatic Payments",
                "Electronic check users churn at a much higher rate. Offer a small monthly bill credit ($3–$5) for enrolling in bank transfer or credit card autopay.",
            )
        )
    if row.get("InternetService") == "Fiber optic" and (
        row.get("OnlineSecurity") == "No" or row.get("TechSupport") == "No"
    ):
        actions.append(
            (
                "Bundle Security & Tech Support",
                "Fiber optic customers without Online Security or Tech Support face elevated churn. Provide a free 3-month trial bundle to increase stickiness.",
            )
        )
    if float(row.get("tenure", 0)) <= 12:
        actions.append(
            (
                "Trigger First-Year Onboarding Check-In",
                "New customers (≤ 12 months) are in the highest-risk lifecycle window. Schedule a proactive support call to verify service quality and billing clarity.",
            )
        )
    if float(row.get("MonthlyCharges", 0)) >= 80:
        actions.append(
            (
                "Conduct Plan Right-Sizing Review",
                "Monthly bill is above $80. Proactively review unused add-ons or offer a tailored value bundle before price sensitivity triggers cancellation.",
            )
        )
    if row.get("PaperlessBilling") == "Yes" and probability >= 0.45:
        actions.append(
            (
                "Send Personalized Digital Retention Offer",
                "Customer uses paperless billing—reach out via email/SMS with a targeted, one-click renewal incentive.",
            )
        )

    if not actions:
        actions.append(
            (
                "Maintain Relationship & Loyalty Perks",
                "Customer profile shows strong retention signals. Keep engagement steady with periodic satisfaction surveys and referral rewards.",
            )
        )

    return actions[:4]
