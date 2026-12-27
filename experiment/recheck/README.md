# Final recheck of the 5-feature two-step design
`recheck.py SEED main|models|leak OUT.pkl` then `report.py DIR` (and `report.py DIR old` for the original method on splits 71-75).
- `results_recheck.txt`: proposed vs all 5 sensors, B only, random follow-up, rotating A/B/C, four other models and the published AI4I rules (scikit-learn 1.6.1, xgboost 3.5.0).
- `results_vs_original.txt`: proposed vs the original 16/31-feature detector + scheduler on the same splits.
- Leak test: 0 of 1,834 scores changed after scrambling unmeasured sensors and all test labels; 0 of 890 after scrambling the future.

**Must be disclosed:** the published AI4I label rules, applied without learning, reach recall 84.38%, accuracy 99.47% and no false alarms with 2.23 sensors
(two-step rule version, hand-set margins). That is the ceiling for cause-based failures in this synthetic dataset. The model learns the limits from data;
it does not beat a user who already knows the rules.
