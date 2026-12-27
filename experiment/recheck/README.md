# Final recheck of the 5-feature two-step design
`recheck.py SEED main|models|leak OUT.pkl` then `report.py DIR` (and `report.py DIR old` for the original method on splits 71-75).
- `results_recheck.txt`: proposed vs all 5 sensors, B only, random follow-up, rotating A/B/C, four other models and the published AI4I rules (scikit-learn 1.6.1, xgboost 3.5.0).
- `results_vs_original.txt`: proposed vs the original 16/31-feature detector + scheduler on the same splits.
- Leak test: 0 of 1,834 scores changed after scrambling unmeasured sensors and all test labels; 0 of 890 after scrambling the future.

**Must be disclosed:** the published AI4I label rules, applied without learning, reach recall 84.38%, accuracy 99.47% and no false alarms with 2.23 sensors
(two-step rule version, hand-set margins). That is the ceiling for cause-based failures in this synthetic dataset. The model learns the limits from data;
it does not beat a user who already knows the rules.

## FINAL CHOICE by the thesis author: 6 features (Speed, Temp_diff, Power, Torque_x_Wear, Type, Temp_age)
`recheck.py SEED main|models|leak OUT.pkl 6`; table in `results_recheck_6_features.txt`. 1% limit, AI4I 2020 failure label:
recall 84.50% (95% CI 79.5-88.5), accuracy 98.60%, false alarms 0.91%, precision 76.39%, 281.4 of 333 caught, 87.2 wrong alarms, 2.27 sensors.
All 5 sensors always: recall 84.86%, accuracy 98.58%. Published baseline (Matzka 2020, 5 sensors): recall 86.7%, accuracy 98.34%.
Leak test repeated with 6 features: 0 of 1,834 and 0 of 890 scores changed.
