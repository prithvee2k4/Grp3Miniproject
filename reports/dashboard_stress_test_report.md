# Dashboard 4,000-Profile Stress Test Report

Run: 2026-11-18T22:32:39+05:30
Scope: monthly electricity bill estimates; consumption predictions remain disabled.

## Executive summary

- Quality holdout: 4,000 observed-bill profiles held out from 5,469 training profiles, with no row overlap.
- R2: 0.515; MAE: INR 323.85; RMSE: INR 471.82.
- MAE improvement over training-mean baseline: 36.6%.
- Within +/- INR 250: 56.8%; +/- INR 500: 79.2%; +/- INR 1,000: 94.8%; within +/- 20% of actual: 25.1%.
- Output completion: 4,000/4,000 finite holdout predictions (100% for this run); non-negative predictions: 3,999/4,000 (99.975%).
- Batch inference: 4,000 predictions in 0.039s median over five runs (101,647 profiles/second) on this machine.

There is no standard single regression accuracy percentage. Threshold rates mean the fraction of cases within a chosen bill-error tolerance; these tolerances are descriptive, not official acceptance criteria. R2 is not percent accuracy. Finite output completion is not prediction accuracy.

## Design and methodology

- Source: `output/analysis_ready_data.csv`; 9,469 rows have usable observed monthly-bill targets.
- Fixed random seed 42; one shuffled 4,000-row holdout and 5,469 training rows.
- Preprocessing was fitted only on training rows. No train/test row overlap was found.
- A fresh model fit scored the holdout. The existing serving artifact (`dashboard_bill_model.pkl`) was separately used for speed and edge-input tests; its predictions were not used for quality scoring because it was trained on the full dataset.
- The holdout covers 21 states, which mostly evaluates interpolation among states also represented in training, not generalization to entirely new states.

## Holdout quality results

| Measure | Result |
|---|---:|
| R2 | 0.515 |
| MAE | INR 323.85 |
| RMSE | INR 471.82 |
| Median absolute error | INR 208.25 |
| 90th percentile absolute error | INR 752.64 |
| Mean signed error (positive means overprediction) | INR 0.40 |
| Training-mean baseline MAE | INR 510.84 |
| MAE reduction against baseline | 36.61% |
| Within +/- INR 250 / 500 / 1,000 | 56.8% / 79.2% / 94.8% |
| Within +/- 20% of actual | 25.1% |
| Actual bill range (median) | INR 53.33 - 3,381.87 (INR 500.00) |
| Negative estimates | 1 |

Negative estimate detail: row 10909 (Tamil Nadu): actual INR 53.33, predicted INR -49.45, error INR 102.78

## Inference stress

| Scenario | Result |
|---|---:|
| Full batch of 4,000 (median of 5 runs) | 0.039s; 101,647 profiles/second |
| 40 chunks of 100 (median of 5 runs) | 0.546s; 7,331 profiles/second |
| 4,000 one-at-a-time calls | 54.485s; 13.62ms/profile average |
| Input data-frame size | 1.23 MiB |
| Serialized model size | 0.45 MiB |
| Edge inputs (all numeric fields missing and unseen state) | 100/100 finite outputs |

Interpretation: 79.2% were within INR 500; 25.1% were within +/- 20%. R2=0.515 describes variance explained on this holdout; it does not mean the model is 51.5% accurate. The existing five-fold dashboard evaluation reports R2 0.511 on shuffled folds versus 0.187 on state-held-out folds (state-held-out MAE INR 445). The latter is the more cautious reference for new states. One impossible negative raw estimate was observed. The dashboard now floors such outputs at INR 0; this guard does not change the model or the raw holdout metrics above.

## Testing limitations

1. One fixed random split, not repeated random seeds or an external independent dataset; metrics can vary by split.
2. The random holdout contains states represented in training. Geographic transfer is materially weaker (existing dashboard state-held-out R2 0.187).
3. Metrics are unweighted and do not prove accuracy for India's population or any particular state.
4. Survey records are from 2019-2020; tariffs, inflation, household use, and bill procedures may have shifted.
5. The recorded target and profile may contain recall, measurement, or survey error. This measures agreement with survey values, not verified utility statements.
6. INR 250/500/1,000 and 20% tolerances are descriptive, not agreed acceptance requirements.
7. Throughput is local sequential inference only: no concurrent users, network/API, cold-start, production deployment, peak memory, or long-duration soak testing.
8. Edge testing covered only missing numeric features and one unseen state; it did not test all invalid values, schema changes, malicious inputs, or UI/form behavior.
9. The 4,000 profiles are observed survey records, not independent synthetic or adversarial inputs.
10. This tests bill estimates only. Consumption predictions remain disabled due to sparse coverage and weak state-held-out performance.

## Reproducibility and files

- Python 3.12.10; pandas 3.1.1; NumPy 2.5.5; scikit-learn 1.9.1.
- Detailed report: `reports/dashboard_stress_test_report.md`
- Per-profile actuals, predictions, and errors: `output/ml_preprocessed/dashboard_stress_test_predictions.csv` (4,000 rows).
- Machine-readable metrics: `output/ml_preprocessed/dashboard_stress_test_summary.json`.
- Fresh fit: 0.58s; holdout prediction: 0.041s.
