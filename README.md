# Customer churn: model pipeline and REST API

Predicts whether a telecom customer will leave, serves the prediction over HTTP, and checks the model for degradation. The monitoring analysis is in [ANALYSIS.md](ANALYSIS.md).

## Run it

Needs Python 3.13. From this folder:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m churn.train              # preprocess, train, evaluate
python -m pytest                   # run the tests
uvicorn churn.api:app              # start the API
```

Open http://localhost:8000/docs, choose **POST /predict**, then **Try it out** and **Execute**. An example customer is already filled in.

With Docker instead:

```bash
docker build -t churn-api .
docker run -p 8000:8000 churn-api
```

The container also runs on hosts that build from a Dockerfile, and it uses the `PORT` variable if the host sets one.

## Endpoints

| Endpoint | Purpose |
|---|---|
| `GET /health` | Is the service up, and which model version is loaded? |
| `GET /model-info` | Test results and settings of the model |
| `POST /predict` | Churn probability for one customer |
| `POST /feedback` | Record whether that customer really left |

## Monitoring

```bash
python -m churn.monitor --simulate   # three example scenarios
python -m churn.monitor              # predictions logged by the API (needs 500+)
```

## Design choices

- **Data:** [IBM Telco Customer Churn](https://github.com/IBM/telco-customer-churn-on-icp4d), 7,043 customers. `TotalCharges` is blank for 11 new customers who have not been billed, so it is set to 0.
- **Left out:** `customerID` carries no information. `gender` is excluded so that it does not directly influence who gets an offer.
- **No leakage:** scaling and encoding are inside the scikit-learn pipeline, so they learn from training data only and are identical in the API.
- **Model choice:** 5-fold cross-validated ROC AUC was 0.849 for logistic regression, 0.840 for gradient boosting and 0.500 for the baseline. Logistic regression scored highest and is the easier one to explain.
- **Threshold:** 0.37, chosen on the validation set for the best F1. The default of 0.5 assumes both kinds of mistake matter equally. With real costs for a lost customer and an offer, it should be set from those.
- **Test set:** used once, after all choices were made.

## Limitations

- The API has no login or rate limit. Add both before exposing it publicly.
- Predictions are stored in SQLite, which suits a demo. Use PostgreSQL for several servers, and a persistent disk or database so a restart does not erase the log.
- The dataset is a single snapshot, so the test cannot show how the model holds up over time.

## Files

```
churn/data.py      load, clean, split
churn/train.py     train, compare, evaluate
churn/api.py       REST API
churn/store.py     prediction log
churn/monitor.py   drift and performance checks
tests/             automated tests
```
