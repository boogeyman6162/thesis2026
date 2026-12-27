# Simplest design: ONE XGBoost, 6 columns, two-step inspection (recommended)

Step 1 measures speed and torque (Control B). If the model score is in the top 10% (cut learned on training machines),
step 2 measures the other sensors (Controls A and C) in the same inspection. Missing values stay NaN.
Date order, unused splits 101-105, 1% limit: recall 86.5% (95% CI 81.8-90.2), accuracy 98.47%, false alarms 0.93%, 2.30 sensors.
Same model with all 5 sensors: 87.4%. Always B only: 80.7%. Random 10% follow-up: 84.0%. Next-Control scheduler (XGBoost): 81.6%.
Raw columns instead of physics columns: 73.8%. Assumes extra sensors can be read in the same inspection.

`simple.py` method + screening (81,82), `tune_xgb.py`, `confirm.py` final test, `rep.py`/`boot.py` tables, `export_and_check.py`.

## Even simpler and now recommended: 4 columns (speed, temperature difference, power, torque x wear)
`simplify_more.py` (splits 81-83) chose it; `final4.py` checked it once on splits 111-115 (Date, 1% limit): recall 86.8%
(95% CI 82.2-90.5), accuracy 98.44%, false alarms 0.98%, 2.30 sensors; all 5 sensors 87.2%; UDI order 86.8%.
At the 0.5% limit 4 columns lose recall (80.8%); there 5 columns (plus Type) keep 84.0%. Tables: results_final4_*.txt.

## Slightly larger, still easy: 6 features = the 4 above + Type + Temp_age (inspections since temperatures were read)
`more_features.py` (screened on 81-83, checked on 121-125; those splits were also used by `more_columns.py`). Date, 1%:
recall 87.0% (95% CI 82.5-90.6), accuracy 98.45%, false alarms 0.96%, 2.26 sensors; UDI 86.9%. 0.5% limit: 83.8% (4 features: 80.6%).

## FINAL CHOICE: 5 features (Speed, Temp_diff, Power, Torque_x_Wear, Type)
Temp_age was dropped: +0.4 recall at the 1% limit but -0.2 at 0.5% and -0.3 at 2%, and it is hard to justify.
Date order, splits 121-125, 1% limit: recall 86.6%, accuracy 98.46%, false alarms 0.94%, 2.29 sensors (results_6_features_date.txt).

**Superseded:** the thesis author chose the 6-feature design; see `../recheck/README.md`.
