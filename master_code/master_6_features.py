# =====================================================================
#  MASTER CODE: 6 FEATURES (A to Z)
#  Two-step sensor inspection with ONE XGBoost model
#
#  Step 1: measure Speed + Torque (Control B)          -> model gives a risk score
#  Step 2: only if the score is suspicious, measure Air, Process and Wear too
#          -> the SAME model scores again and makes the final decision
#
#  Features: Speed, Temp_diff, Power, Torque_x_Wear, Type, Temp_age
#  Needs   : ai4i2020.csv and AI4I-PMDI.csv in the folder below
#  Install : pip install numpy pandas scikit-learn==1.6.1 xgboost==3.5.0
#            (other versions split the machines or grow the trees slightly differently; recall can move by up to about 0.7 point)
# =====================================================================
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from xgboost import XGBClassifier

FOLDER = "."                          # folder that holds the two CSV files
FEATURES = ["Speed", "Temp_diff", "Power", "Torque_x_Wear", "Type", "Temp_age"]

SUSPICIOUS_SHARE = 0.10               # riskiest 10% go to step 2
FALSE_ALARM_LIMIT = 0.01              # alarm threshold allows 1% false alarms on training data
SPLIT_SEEDS = [121, 122, 123, 124, 125]   # 5 repeats of 5-fold = 25 tests

# ---------------------------------------------------------------------
# 1. LOAD AND JOIN THE TWO DATASETS (same 10,000 inspections, joined by UDI)
# ---------------------------------------------------------------------
a = pd.read_csv(f"{FOLDER}/ai4i2020.csv", encoding="utf-8-sig")
a = a.rename(columns={
    "Air temperature [K]": "Air", "Process temperature [K]": "Process",
    "Rotational speed [rpm]": "Speed", "Torque [Nm]": "Torque",
    "Tool wear [min]": "Wear", "Machine failure": "Failure2020"})
p = pd.read_csv(f"{FOLDER}/AI4I-PMDI.csv", encoding="utf-8-sig")
data = a[["UDI", "Type", "Air", "Process", "Speed", "Torque", "Wear", "Failure2020"]].merge(
    p[["UDI", "Date", "System", "Diagnostic"]], on="UDI", validate="1:1")

# ---------------------------------------------------------------------
# 2. SORT EACH MACHINE BY DATE
# ---------------------------------------------------------------------
data["Date"] = pd.to_datetime(data["Date"], dayfirst=True)
data = data.sort_values(["System", "Date", "UDI"]).reset_index(drop=True)

N = len(data)
machine = data["System"].values
position = data.groupby("System").cumcount().values         # 0 = first inspection of a machine
air, process, speed, torque, wear = data[["Air", "Process", "Speed", "Torque", "Wear"]].values.astype(float).T
type_code = data["Type"].map({"L": 0, "M": 1, "H": 2}).values.astype(float)

# Tool wear estimated by counting earlier products (L=2, M=3, H=5 minutes each)
minutes = data["Type"].map({"L": 2, "M": 3, "H": 5})
wear_counted = (minutes.groupby(data["System"]).cumsum() - minutes).values.astype(float)

# ---------------------------------------------------------------------
# 3. TARGET
# ---------------------------------------------------------------------
KNOWN = ["Heat Dissipation Failure", "Power Failure", "Overstrain Failure", "Tool Wear Failure"]
target = data["Diagnostic"].isin(KNOWN).astype(int).values            # what the model learns
any_failure = (data["Diagnostic"] != "No failure").astype(int).values # to find truly normal rows
failure_2020 = data["Failure2020"].values                             # used only for the final score

# ---------------------------------------------------------------------
# 4. FEATURES
#    all_measured=False : only Speed and Torque are new (step 1)
#    all_measured=True  : all five sensors are new (step 2)
#    last_temp          : row where temperatures were last measured (-1 = never)
# ---------------------------------------------------------------------
def make_features(rows, all_measured, last_temp):
    known, last = last_temp >= 0, np.maximum(last_temp, 0)
    if all_measured:
        temp_diff = process[rows] - air[rows]
        wear_now = wear[rows]
        temp_age = np.zeros(len(rows))                                   # just measured
    else:
        temp_diff = np.where(known, process[last] - air[last], np.nan)   # old reading
        wear_now = wear_counted[rows]                                    # counted, not measured
        temp_age = np.where(known, rows - last, np.nan)                  # inspections since measured
    table = {
        "Speed": speed[rows],
        "Temp_diff": temp_diff,
        "Power": torque[rows] * speed[rows] * 2 * np.pi / 60,
        "Torque_x_Wear": torque[rows] * wear_now,
        "Type": type_code[rows],
        "Temp_age": temp_age,
    }
    return np.column_stack([table[f] for f in FEATURES])

# ---------------------------------------------------------------------
# 5. TRAIN ONE XGBOOST (each inspection is shown twice: step-1 view and step-2 view)
# ---------------------------------------------------------------------
def last_reading_for_training():
    """Imitate old temperature readings: 15% random rows + every first inspection are measured."""
    measured = (np.random.default_rng(1).random(N) < 0.15) | (position == 0)
    newest = np.maximum.accumulate(np.where(measured, np.arange(N), -1))
    last = np.full(N, -1)
    last[1:] = newest[:-1]                 # only EARLIER rows
    last[position == 0] = -1               # never from another machine
    return last

TRAIN_LAST = last_reading_for_training()

def train_model(rows):
    X = np.vstack([make_features(rows, False, TRAIN_LAST[rows]),
                   make_features(rows, True, TRAIN_LAST[rows])])
    y = np.tile(target[rows], 2)
    model = XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.05, min_child_weight=2,
                          subsample=0.8, colsample_bytree=0.8, n_jobs=1, random_state=1)
    return model.fit(X, y)

def risk_score(model, X):
    return model.predict(X, output_margin=True)

# ---------------------------------------------------------------------
# 6. RUN THE TWO-STEP INSPECTION IN TIME ORDER
# ---------------------------------------------------------------------
def inspect(model, rows, suspicious_cut):
    score = np.full(N, np.nan)
    last_temp_of = {}                                        # machine -> last temperature row
    for t in range(position[rows].max() + 1):
        now = rows[position[rows] == t]
        if t == 0:                                           # first inspection: measure all, not scored
            last_temp_of = dict(zip(machine[now], now))
            continue
        last = np.array([last_temp_of[m] for m in machine[now]])
        s = risk_score(model, make_features(now, False, last))            # step 1
        again = s >= suspicious_cut
        if again.any():                                                   # step 2
            s[again] = risk_score(model, make_features(now[again], True, last[again]))
            for r in now[again]:
                last_temp_of[machine[r]] = r
        score[now] = s
    scored = rows[position[rows] > 0]
    return scored, score[scored]

# ---------------------------------------------------------------------
# 7. LEARN THE TWO LIMITS FROM TRAINING MACHINES ONLY
# ---------------------------------------------------------------------
def learn_limits(train, fold):
    inner = StratifiedGroupKFold(4, shuffle=True, random_state=3000 + fold)
    parts = [(train_model(train[i]), train[j])
             for i, j in inner.split(train, any_failure[train], machine[train])]
    step1 = np.concatenate([inspect(m, r, np.inf)[1] for m, r in parts])
    suspicious_cut = np.quantile(step1, 1 - SUSPICIOUS_SHARE)
    normal = []
    for m, r in parts:
        q, s = inspect(m, r, suspicious_cut)
        normal.append(s[any_failure[q] == 0])
    normal = np.sort(np.concatenate(normal))[::-1]
    alarm_cut = normal[int(FALSE_ALARM_LIMIT * len(normal))]              # alarm if score is above this
    return suspicious_cut, alarm_cut

# ---------------------------------------------------------------------
# 8. TEST ON UNSEEN MACHINES
# ---------------------------------------------------------------------
results = []
for seed in SPLIT_SEEDS:
    TP = FP = FN = TN = 0
    outer = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
    for fold, (train, test) in enumerate(outer.split(np.zeros(N), any_failure, machine), 1):
        assert not set(machine[train]) & set(machine[test])               # no shared machine
        model = train_model(train)
        suspicious_cut, alarm_cut = learn_limits(train, fold)
        rows, score = inspect(model, test, suspicious_cut)
        alarm, failed = score > alarm_cut, failure_2020[rows] == 1
        TP += (alarm & failed).sum();  FP += (alarm & ~failed).sum()
        FN += (~alarm & failed).sum(); TN += (~alarm & ~failed).sum()
    results.append([TP, FP, FN, TN])

# ---------------------------------------------------------------------
# 9. FINAL ANSWER (average of the 5 repeats)
# ---------------------------------------------------------------------
TP, FP, FN, TN = np.array(results, float).T
print("\n===== RESULT: 6 FEATURES =====")
print(f"Recall          : {100 * np.mean(TP / (TP + FN)):.2f} %")
print(f"Accuracy        : {100 * np.mean((TP + TN) / (TP + FP + FN + TN)):.2f} %")
print(f"False alarm     : {100 * np.mean(FP / (FP + TN)):.2f} %")
print(f"Precision       : {100 * np.mean(TP / (TP + FP)):.2f} %")
print(f"Failures caught : {TP.mean():.1f} out of {(TP + FN).mean():.0f}")
print(f"Wrong alarms    : {FP.mean():.1f}")
