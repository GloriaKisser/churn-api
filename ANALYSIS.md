# Monitoring model performance degradation in production

**Name of interviewee:** ____________________
**Date of assignment:** ____________________

## The model being monitored

The API predicts whether a telecom customer will leave (churn). It is a logistic regression trained on the public IBM Telco Customer Churn dataset (7,043 customers, 26.5% churned). On 1,409 test customers it had not seen:

| ROC AUC | Precision | Recall | F1 |
|---|---|---|---|
| 0.843 | 0.552 | 0.695 | 0.615 |

In plain terms, it finds about 70% of the customers who leave, and about 55% of the customers it flags really do leave. These figures are the baseline for judging live performance.

## Why performance drops

1. **Broken data.** An upstream system changes a unit, a category name or a default value.
2. **Data drift.** The customers change, for example after a price rise or in a new market.
3. **Concept drift.** The customers look the same but behave differently, for example when a competitor launches a better offer.

The main difficulty is delay. We only learn whether a prediction was right weeks later, when the customer stays or leaves. Monitoring therefore needs early warning signs as well as real accuracy.

## What to monitor

| Layer | What is checked | How soon it warns | Alert when |
|---|---|---|---|
| Service | Error rate, response time, uptime | Minutes | Errors above 1%, or p95 response time above 300 ms |
| Data quality | Share of requests rejected by validation | Minutes | Clear jump above the normal level |
| Drift | Population Stability Index (PSI) of every input and of the predicted probability | Daily | PSI of 0.10 warns, 0.25 alerts |
| Performance | ROC AUC, precision and recall against real outcomes | When outcomes arrive | AUC more than 0.05 below baseline |

PSI measures how far live data has moved from the reference data; 0 means no change. The limits above are starting points, to be tuned after a few weeks of real traffic.

**Built in this project:** input validation, prediction logging, a `/feedback` endpoint for real outcomes, and a script (`churn/monitor.py`) for the drift and performance checks. **Still to add for production:** service metrics (e.g. Prometheus and Grafana), a daily schedule and alert delivery.

## Testing the checks

I ran the monitoring script on three scenarios made from the test set. The changes in 2 and 3 are simulated.

| Scenario | Drift check | ROC AUC | Result |
|---|---|---|---|
| 1. Normal traffic | Nothing drifted | 0.843 | OK |
| 2. Monthly prices rise 30% | MonthlyCharges PSI 1.47 | Outcomes not known yet | **ALERT** |
| 3. Competitor wins 40% of customers on one- and two-year contracts | Nothing drifted | 0.595 | **ALERT** |

Scenario 3 matters most. The inputs looked normal, so the drift check saw nothing while the model became much worse. Only real outcomes revealed it. **Drift checks give early warning, but they cannot replace measuring real performance.**

## Responding to an alert

1. **Check the data first.** Fix a broken feed at the source; retraining on bad data makes things worse.
2. **Find where it fails.** Compare results by contract type, tenure and internet service, since a good average can hide one failing group.
3. **Choose the action.** If drift has not hurt accuracy, keep watching. If accuracy has dropped, retrain on recent data.
4. **Release safely.** Run the new model alongside the old one, promote it only if it does better on recent data, and keep the old version ready for rollback.

## A limitation to plan for

Predictions can change outcomes. If a flagged customer gets a discount and stays, the model looks wrong although it helped. Leaving a small random group of flagged customers without an offer gives a fair measure of both the model and the offer.
