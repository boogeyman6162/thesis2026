# Other models, ensembles and hybrids in the same 6-feature two-step design
Same features, thresholds and rule as `master_code/master_6_features.py`; only the model changes.
1. `results_screen_131_133.txt`: 31 models/settings screened on splits not used before.
2. `results_final_121_125_main_candidates.txt`: XGBoost and the three best candidates on the thesis splits.
3. `results_new_141_145.txt`: the same four on another set of unused splits.
4. `results_pooled_vs_xgboost.txt`: machine-bootstrap difference from XGBoost over 2 and 3.

At the 1% limit Extra Trees gains +0.6 recall points (95% CI -0.4 to +1.8), so the gain is not proven; at the 0.5% limit it is +2.4 (0.8 to 4.1).
Voting ensembles are not better than a single Extra Trees model.
The remaining single models are still running on splits 121-125.
