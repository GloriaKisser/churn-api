"""Step 1: load, clean and split the data."""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "telco.csv"
ARTIFACTS = ROOT / "artifacts"
SEED = 42

NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL = [
    "SeniorCitizen", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod",
]
FEATURES = NUMERIC + CATEGORICAL  # customerID and gender are left out on purpose


def load_data(path=DATA_PATH):
    """Return (X, y), where y is 1 for customers who churned."""
    df = pd.read_csv(path)
    # TotalCharges is blank for brand-new customers (tenure 0), who have not
    # been billed yet. The correct value is 0, not the column average.
    total = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = total.mask(total.isna() & (df["tenure"] == 0), 0.0)
    if df[FEATURES].isna().any().any():
        raise ValueError("Unexpected missing values in the dataset")
    return df[FEATURES], (df["Churn"] == "Yes").astype(int)


def split_data(X, y):
    """60% train, 20% validation, 20% test, with the same churn rate in each."""
    X_rest, X_test, y_rest, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=SEED)
    X_train, X_val, y_train, y_val = train_test_split(
        X_rest, y_rest, test_size=0.25, stratify=y_rest, random_state=SEED)
    return X_train, X_val, X_test, y_train, y_val, y_test
