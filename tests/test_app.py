import numpy as np
import pytest
from fastapi.testclient import TestClient

from churn.api import Customer, app
from churn.data import load_data, split_data
from churn.monitor import psi
from churn.store import load_predictions

EXAMPLE = Customer.model_config["json_schema_extra"]["example"]


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("PREDICTIONS_DB", str(tmp_path / "test.db"))
    with TestClient(app) as c:
        yield c


def test_cleaning_and_split():
    X, y = load_data()
    assert len(X) == 7043 and not X.isna().any().any()
    assert (X.loc[X["tenure"] == 0, "TotalCharges"] == 0).all()
    train, val, test, *_ = split_data(X, y)
    assert len(set(train.index) | set(val.index) | set(test.index)) == len(X)


def test_predict_then_feedback(client):
    result = client.post("/predict", json=EXAMPLE).json()
    assert 0 <= result["churn_probability"] <= 1
    body = {"prediction_id": result["prediction_id"], "churned": True}
    assert client.post("/feedback", json=body).status_code == 200
    saved = load_predictions(result["model_version"])
    assert len(saved) == 1 and saved.loc[0, "churned"] == 1


def test_risky_customer_scores_higher(client):
    loyal = {**EXAMPLE, "tenure": 70, "TotalCharges": 5985.0, "Contract": "Two year"}
    risky_p = client.post("/predict", json=EXAMPLE).json()["churn_probability"]
    assert risky_p > client.post("/predict", json=loyal).json()["churn_probability"]


@pytest.mark.parametrize("change", [
    {"tenure": -1}, {"Contract": "Weekly"}, {"MonthlyCharges": "lots"}, {"extra": 1}])
def test_bad_input_is_rejected(client, change):
    assert client.post("/predict", json={**EXAMPLE, **change}).status_code == 422


def test_unknown_feedback_id(client):
    body = {"prediction_id": "nope", "churned": True}
    assert client.post("/feedback", json=body).status_code == 404


def test_psi():
    x = np.random.default_rng(0).normal(size=5000)
    assert psi(x, x, True) == pytest.approx(0)
    assert psi(x, x + 1, True) > 0.25
