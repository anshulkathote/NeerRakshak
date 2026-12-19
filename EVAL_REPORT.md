# EVAL_REPORT.md  (SDG-04 anomaly / QC module)

## 1. Track & team
- Track: SDG-04, Real-time groundwater resource evaluation and crisis decision OS (Nagpur / DWLR) - QC + anomaly module
- Team / repo / freeze commit: <fill in>  |  Run: `streamlit run app.py`

## 2. Dataset & split hygiene
- `data/dwlr_nagpur.csv`, 299,164 rows, 91 Nagpur stations, 2022-12-19 to 2025-12-31, 6-hourly, unit m (negative = below ground)
- Chronological split: train < 2024-07-01 (152,887 valid rows) | val 2024-07-01..2024-12-31 (63,802) | test >= 2025-01-01 (80,576). No random splitting.
- Station stats / thresholds from TRAIN only; per-station sigma and z-thresholds (z_hi=10, z_lo=5) chosen on VAL only; test touched only by `scripts/run_eval.py`.
- Seed 42 everywhere (XGBoost, Isolation Forest, injections). No labels exist, so no supervised anomaly metrics are reported.

## 3. Quantitative results
| Metric (TEST, 1-step expected reading) | XGBoost | Persistence baseline |
|---|---:|---:|
| MAE (m) | 0.150 | 0.187 |
| RMSE (m) | 0.908 | 1.085 |
| R2 level   | 0.9353   | - |

Fault-vs-real-event suite (12 real test segments x 7 injected scenarios, SYNTHETIC; not field accuracy):
| Scenario | Correctly classified | False crisis alert | Naive no-QC false crisis |
|---|---:|---:|---:|
| depletion | 92% | 0% | 0% |
| drift | 75% | 42% | 0% |
| drop | 92% | 0% | 100% |
| flatline | 100% | 8% | 0% |
| high | 92% | 0% | 0% |
| missing | 100% | 0% | 0% |
| spike | 92% | 0% | 100% |

QC ablation: single-reading spikes/drops raise a false crisis in 100 % of trials.

## 4. Ablation / failure analysis
- Biggest gain: temporal confirmation (suspect -> resolve by what follows) instead of alerting on one reading.
- Failures: noisy pumped stations (e.g. Pota_2) mask 3-10 m injected faults; slow drift that stays below depletion rates is detected only when peers do not share it; drift that crosses a threshold still raises a crisis alert, flagged "verify".

## 5. Hardware & runtime
- 1 CPU, 16 GB RAM. Training ~7 s. Live engine ~10 ms/reading (XGBoost ~0.2 ms, Isolation Forest ~7-10 ms single-row).

## 6. Reproduce
`python scripts/train_all.py && python scripts/run_eval.py 12 && python -m pytest -q tests`
