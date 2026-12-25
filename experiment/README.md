# Improved scheduler + detector experiment

Install: `pip install pandas scikit-learn xgboost joblib`. Run from this folder.

1. `python 1_reproduce_original.py date` - original Steps 1-12 (RF scheduler, RF detector)
2. `python 2_validation_choice.py` - design choice, validation machines only
3. `python 3_ablation_test.py main 4` - ablations on test machines (60% training data)
4. `python 4_final.py 2026,11 4` and `python 4_final.py 12,13,14 4` - final method, five splits
5. `python 5_report.py` - tables, failure types, confidence intervals (needs steps 1 and 4)
6. `python 6_leakage_check.py` - scrambles future and unmeasured values

Final (mean of five splits, 323 rule-based failures): recall 78.0% at the 1% false-alarm target,
82.5% at 2%. Physics features (temperature difference, power, torque x wear) mirror the rules that
generated the synthetic labels; always report the "without physics" ablation next to them.
