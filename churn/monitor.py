"""Step 5: check live predictions for drift and lower accuracy.

python -m churn.monitor             check predictions logged by the API
python -m churn.monitor --simulate  show the checks on three made-up scenarios
"""
import argparse
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from churn.data import ARTIFACTS, CATEGORICAL, FEATURES, NUMERIC, SEED, load_data, split_data
from churn.store import load_predictions
from churn.train import evaluate

PSI_WARN, PSI_ALERT = 0.10, 0.25  # common rules of thumb
MAX_AUC_DROP = 0.05
MIN_ROWS = 500  # smaller samples give noisy results and false alarms


def psi(reference, live, numeric):
    """Population Stability Index: 0 means both samples have the same shape."""
    if numeric:
        edges = np.unique(np.quantile(reference, np.linspace(0, 1, 11)))[1:-1]
        reference, live = np.digitize(reference, edges), np.digitize(live, edges)
    r = pd.Series(reference).astype(str).value_counts(normalize=True)
    p = pd.Series(live).astype(str).value_counts(normalize=True)
    r, p = r.align(p, fill_value=0)
    r, p = r.clip(lower=1e-4), p.clip(lower=1e-4)
    return float(((p - r) * np.log(p / r)).sum())


def check(live, reference, info):
    """Return a report. `live` needs the features, probability and churned."""
    if len(live) < MIN_ROWS:
        return {"status": "NOT ENOUGH DATA", "rows": len(live), "needed": MIN_ROWS}
    drift = {c: round(psi(reference[c], live[c], c in NUMERIC), 3)
             for c in NUMERIC + CATEGORICAL}
    drift["probability"] = round(psi(reference["probability"], live["probability"], True), 3)
    drifted = {c: v for c, v in sorted(drift.items(), key=lambda x: -x[1]) if v >= PSI_WARN}
    status = ("ALERT" if max(drift.values()) >= PSI_ALERT else
              "WARN" if drifted else "OK")
    report = {"status": status, "rows": len(live), "drifted": drifted}

    labelled = live[live["churned"].notna()]
    if len(labelled) >= MIN_ROWS and labelled["churned"].nunique() == 2:
        y = labelled["churned"].astype(int)
        report["performance"] = evaluate(y, labelled["probability"], info["threshold"])
        report["auc_drop"] = round(
            info["test_metrics"]["roc_auc"] - roc_auc_score(y, labelled["probability"]), 4) + 0.0
        if report["auc_drop"] > MAX_AUC_DROP:
            report["status"] = "ALERT"
    else:
        report["performance"] = f"needs {MIN_ROWS} known outcomes, have {len(labelled)}"
    return report


def simulate(model, reference, info):
    X, y = load_data()
    _, _, X_test, _, _, y_test = split_data(X, y)
    rng = np.random.default_rng(SEED)

    def run(X_live, y_live):
        probability = model.predict_proba(X_live[FEATURES])[:, 1]
        return check(X_live.assign(probability=probability, churned=y_live), reference, info)

    # Prices rise 30%. We do not know how customers would react, so no outcomes.
    price_rise = X_test.assign(MonthlyCharges=X_test["MonthlyCharges"] * 1.3)
    # Same customers, but a rival now wins over 40% of loyal contract customers.
    poached = (X_test["Contract"] != "Month-to-month") & (rng.random(len(X_test)) < 0.4)
    return {
        "1. normal traffic": run(X_test, y_test),
        "2. price rise (inputs change)": run(price_rise, np.nan),
        "3. new competitor (behaviour changes)": run(X_test, y_test.mask(poached, 1)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--simulate", action="store_true")
    args = parser.parse_args()
    info = json.loads((ARTIFACTS / "metrics.json").read_text())
    reference = pd.read_csv(ARTIFACTS / "reference.csv", keep_default_na=False)
    if args.simulate:
        report = simulate(joblib.load(ARTIFACTS / "model.joblib"), reference, info)
    else:
        report = check(load_predictions(info["model_version"]), reference, info)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
