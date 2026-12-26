"""Steps 2 and 3: train, choose and evaluate a model. Run: python -m churn.train"""
import json
from datetime import datetime, timezone

import joblib
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from churn.data import ARTIFACTS, CATEGORICAL, NUMERIC, SEED, load_data, split_data


def build_pipeline(classifier):
    """Keep preprocessing with the model so training and serving always match."""
    preprocess = ColumnTransformer([
        ("numeric", StandardScaler(), NUMERIC),
        ("categorical",
         OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
    ])
    return Pipeline([("preprocess", preprocess), ("classifier", classifier)])


def choose_threshold(y_true, probability):
    """Pick the cut-off with the best F1 score (validation data only)."""
    grid = np.round(np.arange(0.10, 0.91, 0.01), 2)
    scores = [f1_score(y_true, probability >= t) for t in grid]
    return float(grid[int(np.argmax(scores))])


def evaluate(y_true, probability, threshold):
    predicted = (np.asarray(probability) >= threshold).astype(int)
    return {
        "roc_auc": round(roc_auc_score(y_true, probability), 4),
        "pr_auc": round(average_precision_score(y_true, probability), 4),
        "precision": round(precision_score(y_true, predicted, zero_division=0), 4),
        "recall": round(recall_score(y_true, predicted), 4),
        "f1": round(f1_score(y_true, predicted), 4),
        "brier": round(brier_score_loss(y_true, probability), 4),
        "confusion_matrix": confusion_matrix(y_true, predicted).tolist(),
    }


def main():
    X, y = load_data()
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)

    candidates = {
        "baseline": DummyClassifier(strategy="prior"),
        "logistic_regression": LogisticRegression(max_iter=2000),
        "gradient_boosting": HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=150, max_leaf_nodes=15, random_state=SEED),
    }
    folds = StratifiedKFold(5, shuffle=True, random_state=SEED)
    cv = {}
    for name, classifier in candidates.items():
        scores = cross_val_score(build_pipeline(classifier), X_train, y_train,
                                 cv=folds, scoring="roc_auc")
        cv[name] = {"mean": round(scores.mean(), 4), "std": round(scores.std(), 4)}

    best = max(cv, key=lambda name: cv[name]["mean"])
    model = build_pipeline(candidates[best]).fit(X_train, y_train)
    threshold = choose_threshold(y_val, model.predict_proba(X_val)[:, 1])
    # The test set is used once, here, after every choice has been made.
    test_metrics = evaluate(y_test, model.predict_proba(X_test)[:, 1], threshold)

    now = datetime.now(timezone.utc)
    report = {
        "model_version": now.strftime("%Y%m%d-%H%M%S"),
        "model": best,
        "threshold": threshold,
        "rows": {"train": len(X_train), "validation": len(X_val), "test": len(X_test)},
        "churn_rate": round(float(y.mean()), 4),
        "cv_roc_auc": cv,
        "test_metrics": test_metrics,
    }
    ARTIFACTS.mkdir(exist_ok=True)
    joblib.dump(model, ARTIFACTS / "model.joblib")
    (ARTIFACTS / "metrics.json").write_text(json.dumps(report, indent=2))
    # The validation set is the picture of "normal" that live data is compared to.
    X_val.assign(probability=model.predict_proba(X_val)[:, 1]).to_csv(
        ARTIFACTS / "reference.csv", index=False)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
