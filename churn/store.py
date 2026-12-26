"""Save each prediction, and later its real outcome, so we can monitor the model."""
import json
import os
import sqlite3
from contextlib import closing
from datetime import datetime, timezone

import pandas as pd

from churn.data import ROOT


def connect():
    db = sqlite3.connect(os.getenv("PREDICTIONS_DB", str(ROOT / "predictions.db")))
    db.execute("""CREATE TABLE IF NOT EXISTS predictions (
        id TEXT PRIMARY KEY, created_at TEXT, model_version TEXT,
        features TEXT, probability REAL, churned INTEGER)""")
    return db


def save_prediction(prediction_id, model_version, features, probability):
    with closing(connect()) as db, db:
        db.execute("INSERT INTO predictions VALUES (?, ?, ?, ?, ?, NULL)",
                   (prediction_id, datetime.now(timezone.utc).isoformat(),
                    model_version, json.dumps(features), probability))


def save_outcome(prediction_id, churned):
    """Return False if the prediction does not exist."""
    with closing(connect()) as db, db:
        cursor = db.execute("UPDATE predictions SET churned = ? WHERE id = ?",
                            (int(churned), prediction_id))
        return cursor.rowcount == 1


def load_predictions(model_version):
    with closing(connect()) as db:
        rows = db.execute("SELECT features, probability, churned FROM predictions "
                          "WHERE model_version = ?", (model_version,)).fetchall()
    return pd.DataFrame([{**json.loads(f), "probability": p, "churned": c}
                         for f, p, c in rows])
