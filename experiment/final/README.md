# Final method (use this folder; `v2` and the numbered scripts are earlier stages)

`data.py` load + folds, `method.py` detector and look-ahead scheduler, `run.py` final test, `original.py` first thesis
pipeline on the same splits, `report.py` tables, `leakage_check.py`, `export_matrices.py`.

Run: `python run.py date 0 1`, `python run.py udi 0 1`, `python original.py date`, `python report.py date`
(pip install pandas scikit-learn xgboost joblib).

Design was selected on splits 61-63 (`../v2/lab*.py`) and tested once on splits 71-75. All splits reuse one synthetic dataset.
Date order, 1% false-alarm limit: recall 85.3% (95% CI 80.6-89.1), accuracy 98.45%, false alarms 0.91%.
Original pipeline on the same splits: 56.0%, 97.43%, 0.98%. All five sensors: 88.4%. Without physics features: 75.3%.
The gain over "always B" (+2.8) and "A every 21" (+2.0) is not statistically proven; over random Control (+21.8) it is.

Second tuning round: `tune1.py` (splits 81-83) picked gain margins for the scheduler; `run_tuned.py` checked them once on
splits 91-95 and they did NOT beat the untuned scheduler, so the design is unchanged. Untuned, splits 91-95, Date, 1%:
recall 85.5, accuracy 98.54, false alarms 0.82.
