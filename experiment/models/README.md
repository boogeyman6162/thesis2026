# Other models, ensembles and hybrids in the same 6-feature two-step design
Same features, machine splits, 10% suspicion and 1% alarm rule as the XGBoost design; only the model changes. Label: AI4I 2020 Machine failure.
1. `results_screen_131_133.txt`: 31 models/settings on unused splits; one setting per family kept.
2. `results_final_121_125.txt`: thesis splits. 3. `results_new_141_145.txt`: best candidates on another unused set.
4. `results_pooled_vs_xgboost.txt`: difference to XGBoost over the 10 repeats of 2 and 3 (machine bootstrap).

Recall at 1%: Extra Trees (150 trees, all features per split) 85.05 / 85.11, XGBoost 84.50 / 84.44 (splits 121-125 / 141-145).
Pooled difference +0.60 points [-0.41, +1.82] at the 1% limit and +2.37 [+0.81, +4.12] at the 0.5% limit.
Voting ensembles are no better than Extra Trees alone. Adding a neural network lowers recall.
XGBoost had 82.5% recall on screening splits 131-133, so its recall depends somewhat on the split.

## Ranking by F1 (`ranking.py`, `ranking_final_121_125.csv`)
Splits 121-125, 1% alarm limit, AI4I 2020 label, 333 failures in 9,880 scored inspections. Averages of 5 repeats; every count was checked against scikit-learn.
Settings: the setting with the best F1 on the screening splits 131-133 represents each family (LightGBM: default instead of 300 trees, F1 79.1 against 77.5 there; the two CatBoost settings tied and depth 7 was kept). XGBoost keeps the settings of the thesis.
Only the 95% interval of the difference to XGBoost shows whether a rank is certain: the first 14 models in the one-row-per-family table overlap with XGBoost.
The order changes with the splits: on 141-145 the voting of all 6 tree models was first (80.6), Extra Trees second (80.4), XGBoost last of the four tested (79.7). The Decision Tree had the highest F1 on 131-133 (81.2) with 77.4% recall, but only 77.6 on 121-125 (standard deviation 5.5 between repeats).

## No multiplied features (`raw_search.py`, `results_raw_final.txt`)
Two-step sensing with the original AI4I columns, or with the Process-Air gap in place of the two temperatures. Models and settings were chosen on splits 131-133 and measured once on 121-125.
At the 1% limit, Extra Trees: original columns 76.10% recall, gap 82.34%. With all five sensors always measured: 75.98% and 82.28%. So the two-step rule loses no recall in either case.
At the 2% limit the gap version reaches 84.56% recall, with 97.59% accuracy and about 187 wrong alarms.

## One easy extra feature (`easy_features.py`, `results_easy_features_screen.txt`, `results_easy_features_final.txt`)
Type, Speed, Torque, Wear, Gap plus Power (torque x speed), Extra Trees, two-step sensing, 1% limit: recall 85.05% / 85.05%, accuracy 98.62% / 98.56% on splits 121-125 / 141-145.
The earlier 6 features with XGBoost: 84.50% / 84.44%. The difference is within its interval, so the two are practically equal. Chosen on splits 131-133.
Adding torque x wear as a seventh feature: 85.89% / 85.77%.

Temp_age instead of Power (`results_gap_age_final.txt`): recall 81.80% / 82.34%, accuracy 98.53% / 98.54%, 2.22 sensors. No recall gain over the 5-feature gap version (82.34% / 82.10%).

Type encoding without power (`type_encoding.py`, `results_type_encoding.txt`): 0/1/2 and 1/2/3 give identical results (82.22% recall); one-hot gives 81.62%. The 0.1 point to the 82.34% above comes only from the column order.
The earlier 6 features without power fall to about 69-70% recall, because torque is then only present inside torque x wear.

## Small easy matrix (`small_matrix.py`, `results_small_screen.txt`, `results_small_final.txt`) - recommended design
Type, Speed, Gap (Process - Air), Power (Torque x Speed), Strain (Torque x Wear) with Extra Trees; Temp_age is not needed. Chosen among nine matrices on splits 131-133.
Splits 121-125: recall 85.29%, accuracy 98.61%, 88.8 wrong alarms, 2.29 sensors; all five sensors always: 85.47%. Splits 141-145: 85.35%, 98.64%.
Code: `master_code/COLAB_FINAL_5_features.txt`. Power and Strain repeat the formulas behind the synthetic failure labels, which must be disclosed.

## Without history (`no_history.py`, `results_no_history_screen.txt`, splits 131-133 only)
Step 1 sees only Type, Speed and Torque; everything that needs an unmeasured sensor is blank. At a 10% follow-up (2.3 sensors) the best recall is 58% (original columns), 58% (gap) and 62% (five features), against 75%, 81% and 86% with history on the same splits. Sending 30% to step 2 (2.9 sensors) gives at most 74%, 79% and 81%. An earlier version of this section had lower numbers for the original columns and the five features, caused by a column mix-up (process temperature and power shared one letter).

## Other methods without products (`gap_methods.py`, `results_gap_methods_screen.txt`, `results_gap_methods_final.txt`)
Type, Speed, Torque, Wear, Gap with history. One Extra Trees model per failure cause gives 82.58% recall against 82.22% for one model (splits 121-125) and 82.70% against 81.98% (141-145); the F1 differences are not certain. One model per step, more trees, more training views and more follow-up do not help clearly.

## Best version without products (`gap_direction.py`, `results_gap_direction_screen.txt`, `results_gap_direction_final.txt`)
Type, Speed, Torque, Wear, Gap with history. For each failure cause (heat, power high, power low, overstrain, tool wear) one Extra Trees and one SVM (degree-2 polynomial kernel); the two risks are averaged. Chosen on splits 131-133.
Recall 84.38% / 84.26%, accuracy 98.63% / 98.64%, 2.29 sensors on splits 121-125 / 141-145. One Extra Trees model: 82.22% / 81.98%. F1 gain +1.77 [0.20, 3.59] and +1.90 [0.38, 3.71].
The degree-2 kernel combines columns in pairs inside the SVM, so the model can learn products itself; no product column is given. Telling the trees only the direction of each column did not help.

## Two temperatures or the gap, with and without Type (`results_two_temperatures_type.txt`, splits 121-125, Extra Trees)
Recall: Type + gap 82.22%, no Type + gap 79.82%, Type + two temperatures 76.10%, no Type + two temperatures 74.11%.

## Automatic pairs (`better.py`, `results_better_final.txt`) - main design
The training matrix stays Type, Speed, Torque, Wear, Gap. Inside the model, all 10 pairwise products of these five columns are made automatically (`PolynomialFeatures`, interaction only) before Extra Trees; no formula is picked by hand. Two of the ten (Torque x Speed, Torque x Wear) are formulas behind the synthetic labels, which must be disclosed.
Chosen on splits 131-133. 1% limit, 2.29 sensors: recall 85.05%, accuracy 98.65%, precision 77.15% on 121-125, and 84.80%, 98.64%, 77.04% on the never-used splits 151-155. All five sensors always: 84.80% and 84.50% recall.
Caught by cause on 121-125: heat 101.8/105, overstrain 97.8/98, power 77.6/78, tool wear 6.0/42, no listed cause 0/9. Tool wear failures are random in the data, so little recall is left to gain without more false alarms.
A tool-life rule and monotone XGBoost were also tried on 131-133 and did not help.

## The paper's model rebuilt (`baseline_rebuild.py`)
Bagged trees on the six original columns with all sensors, alarm limit set on the test rows so that false alarms equal the paper's 1.25%: recall 79.2% with random folds, 74.2% on unseen machines. The paper's 86.7% was not reproduced; it gives no code or model settings.

## Main design with Air and Process as separate columns (`two_temps_pairs.py`, `results_two_temps_pairs.txt`, splits 121-125)
Same model, two-step rule, limits and label as the main notebook; only the Gap column is replaced by Air and Process. Recall 79.40% against 85.05% with Gap, lower on all five seeds; most of the loss is heat failures (96.0 against 110.8 of 114 caught). Products of two columns cannot give a difference. If the model also subtracts every pair of columns automatically (`two_diff`), recall is 84.38% with the two temperatures still separate in the matrix.
What each automatic step adds with the two temperatures separate: nothing 75.74% recall (`two_plain`), only products 79.40% (`two`), only subtractions 80.84% (`two_only_diff`), both 84.38% (`two_diff`).

## Nine models with Air and Process as separate columns (`master_code/COLAB_2_temperatures_9_models.ipynb`, `results_2_temperatures_9_models.csv`)
Every model gets the same six columns and the same automatic products and subtractions. The earlier settings of XGBoost, LightGBM, Random Forest and SVM were compared by F1 on splits 131-133 and the better one kept; the table is from splits 121-125. Random Forest (F1 80.64), Extra Trees (80.43) and the soft-voting ensemble (80.23) are practically equal.

## Which automatic pairs matter (`which_pairs.py`, `results_which_pairs.txt`)
Extra Trees, six columns with Air and Process separate. By share of split gain the first three of the 36 values are Process - Air (13.8%), Torque x Wear (10.8%) and Torque x Speed (7.8%). Splits 131-133: all 30 pairs 84.18% recall, only these three 85.09%, all except these three 73.77%, none 74.97%. Only these three on 121-125: recall 85.53%, accuracy 98.67%, precision 77.42% (all 30: 84.38%, 98.62%, 76.83%); on 151-155: 85.17% against 84.50%. The three pairs match the formulas behind the synthetic heat, overstrain and power labels, which must be disclosed.

## Nine models with only the three useful pairs (`master_code/COLAB_3_pairs_9_models.ipynb`, `results_3_pairs_9_models.csv`, splits 121-125)
Six columns in the matrix; every model computes Process - Air, Torque x Speed and Torque x Wear inside its pipeline. Model settings are the ones used with all pairs. Extra Trees: recall 85.53%, accuracy 98.67%, precision 77.42%, F1 81.26, 2.29 sensors; all five sensors always: 85.11%. Random Forest is close (F1 80.89).

## SHAP and LIME for the final notebook (`explain_3_pairs.py`, `results_explain_3_pairs.txt`)
All 333 failures of seed 121, each explained by a model that never saw its machine. SHAP on the six matrix columns follows the failure causes: heat = Air, Speed, Torque; power = Torque; overstrain = Torque, Wear; tool wear = Wear. Air and Process enter the model mainly through their difference, so their values must be read together. LIME's local fit is weak (mean R2 0.19) and its top column agrees with SHAP in 19 of 30 failures, so SHAP is the one to report.

## Limits per fold (`results_thresholds_per_fold.csv`, block 6B of `COLAB_3_pairs_9_models.ipynb`)
Extra Trees, three pairs, splits 121-125: the suspicion limit averages 0.0469 (0.0378-0.0567) and the alarm limit 0.2504 (0.2289-0.2717) over the 25 outer folds. Applying them again gives the reported 85.53% recall and 2.29 sensors.

## Final notebook (`master_code/COLAB_FINAL.ipynb`)
Six columns, three internal calculations, nine models, then the result table, ROC and Precision-Recall curves, the confusion matrix, SHAP and LIME. The always-five-sensors comparison is left out; the scores are unchanged. Run from start to end in a fresh environment; the outputs are saved in the file.
Pooled over the 25 tests, ROC AUC / average precision: Extra Trees 0.971 / 0.884, Random Forest 0.974 / 0.891, Ensemble 0.977 / 0.891, LightGBM 0.976 / 0.874, XGBoost 0.976 / 0.870. Extra Trees has the highest recall at the 1% alarm limit but not the highest AUC.
LIME uses continuous columns and samples around the instance: mean local R2 0.42 on 40 unseen failures against 0.19 with the default setting, and 0.65 for UDI 8027.

## Confidence checks for the final notebook (`confidence_checks.py`, `results_confidence_checks.txt`)
Extra Trees, splits 121-125. Failures with a heat, power or overstrain cause: 279.6 of 281 caught; tool wear only: 5.2 of 43; no listed cause: 0 of 9. Recall in single tests ranges from 73% to 93% (about 67 failures per test). With shuffled labels recall falls to 0.9%, so the pipeline does not leak the answer. The published label formulas applied directly, with all five sensors and no learning, catch 281 of 333 with no wrong alarms; the model does not beat them in accuracy, which must be disclosed.

The final notebook also explains one inspection (UDI 8027, overstrain) with a SHAP waterfall (block 22) and LIME's own view plus a png (block 23). The waterfall is drawn from the SHAP values directly, because `shap.plots.waterfall` turns the arrows of very small bars the wrong way.
