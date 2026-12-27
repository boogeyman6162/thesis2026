# Other models, ensembles and hybrids in the same 6-feature two-step design
Same features, machine splits, 10% suspicion and 1% alarm rule as the XGBoost design; only the model changes. Label: AI4I 2020 Machine failure.
1. `results_screen_131_133.txt`: 31 models/settings on unused splits; one setting per family kept.
2. `results_final_121_125.txt`: thesis splits. 3. `results_new_141_145.txt`: best candidates on another unused set.
4. `results_pooled_vs_xgboost.txt`: difference to XGBoost over the 10 repeats of 2 and 3 (machine bootstrap).

Recall at 1%: Extra Trees (150 trees, all features per split) 85.05 / 85.11, XGBoost 84.50 / 84.44 (splits 121-125 / 141-145).
Pooled difference +0.60 points [-0.41, +1.82] at the 1% limit and +2.37 [+0.81, +4.12] at the 0.5% limit.
Voting ensembles are no better than Extra Trees alone. Adding a neural network lowers recall.
XGBoost had 82.5% recall on screening splits 131-133, so its recall depends somewhat on the split.
