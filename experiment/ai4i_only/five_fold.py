"""Two-step method on AI4I 2020 only. Plain stratified 5-fold CV: 8,000 train / 2,000 test rows.
usage: python five_fold.py <folder with ai4i2020.csv>"""
import sys
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer

df = pd.read_csv(sys.argv[1] + "/ai4i2020.csv", encoding="utf-8-sig").sort_values("UDI").reset_index(drop=True)
n = len(df)
y = df["Machine failure"].values
wear_real = df["Tool wear [min]"]
tool = (wear_real.diff() < 0).cumsum().values            # a new tool starts when wear goes back
visit = df.groupby(tool).cumcount().values
minute = df["Type"].map({"L": 2, "M": 3, "H": 5})
wear_count = (minute.groupby(tool).cumsum() - minute).values
cols = ["Type", "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]", "Air temperature [K]", "Process temperature [K]"]
data = df[cols].assign(Type=df["Type"].map({"L": 0, "M": 1, "H": 2})).values.astype(float)

def get_features(rows, full, last):
    X = data[rows]
    if not full:
        X[:, 3] = wear_count[rows]
        X[:, 4:] = data[last, 4:]
        X[last == -1, 4:] = np.nan
    return X

measured = (np.random.default_rng(1).random(n) < 0.15) | (visit == 0)
train_last = pd.Series(range(n)).where(measured).ffill().shift().where(visit > 0, -1).astype(int).values

def add(X):
    return np.column_stack([X, X[:, 5] - X[:, 4], X[:, 2] * X[:, 1], X[:, 2] * X[:, 3]])

MODELS = {"Extra Trees": lambda: ExtraTreesClassifier(150, min_samples_leaf=2, max_features=None, random_state=1),
          "Random Forest": lambda: RandomForestClassifier(150, min_samples_leaf=5, random_state=1)}

def train(name, rows, label):
    X = np.vstack([get_features(rows, False, train_last[rows]), get_features(rows, True, train_last[rows])])
    return make_pipeline(SimpleImputer(strategy="median"), FunctionTransformer(add), MODELS[name]()).fit(X, np.tile(label[rows], 2))

def inspect(model, rows, mode, limit1=None):
    rows = np.sort(rows)
    last = rows - visit[rows]                            # temperature measured when the tool was new
    step1 = model.predict_proba(get_features(rows, False, last))[:, 1]
    full = model.predict_proba(get_features(rows, True, last))[:, 1]
    new = visit[rows] == 0                               # new tool: everything is measured
    if mode == "all 5": return rows, full, np.full(len(rows), 5)
    risk = np.where(new, full, step1); sensor = np.where(new, 5, 2)
    if mode == "only 2": return rows, risk, sensor
    t = tool[rows]; left = ~new; idx = np.arange(len(rows))
    while True:
        risky = np.where(left & (risk > limit1))[0]
        if len(risky) == 0: return rows, risk, sensor
        first = risky[np.unique(t[risky], return_index=True)[1]]
        change = np.zeros(len(rows), bool)
        for k in first:
            left[(t == t[k]) & (idx <= k)] = False
            later = (t == t[k]) & (idx > k)
            last[later] = rows[k]; change |= later
        if change.any(): risk[change] = model.predict_proba(get_features(rows[change], False, last[change]))[:, 1]
        risk[first] = full[first]; sensor[first] = 5

def one_fold(name, seed, fold, tr, te, label):
    assert len(tr) == 8000 and len(te) == 2000 and not set(tr) & set(te)
    inner = [(train(name, tr[a], label), tr[b]) for a, b in StratifiedKFold(4, shuffle=True, random_state=3000 + fold).split(tr, label[tr])]
    s1 = []
    for m, r in inner:
        q, risk, _ = inspect(m, r, "only 2"); s1.append(risk[visit[q] > 0])
    limit1 = np.quantile(np.concatenate(s1), 0.90)
    final = train(name, tr, label); out = []
    for mode in ["only 2", "two-step", "all 5"]:
        normal = []
        for m, r in inner:
            q, risk, _ = inspect(m, r, mode, limit1); normal.extend(risk[label[q] == 0])
        normal = sorted(normal, reverse=True); limit2 = normal[int(0.01 * len(normal))]
        q, risk, s = inspect(final, te, mode, limit1)
        a = risk > limit2; f = label[q] == 1
        out.append([name, mode, seed, fold, (a & f).sum(), (a & ~f).sum(), (~a & f).sum(), (~a & ~f).sum(), s.sum()])
    return out

def score(d):
    N = d.TP + d.FP + d.FN + d.TN
    return pd.DataFrame({"Recall": 100*d.TP/(d.TP+d.FN), "Accuracy": 100*(d.TP+d.TN)/N, "Precision": 100*d.TP/(d.TP+d.FP),
        "F1": 200*d.TP/(2*d.TP+d.FP+d.FN), "False alarm": 100*d.FP/(d.FP+d.TN), "Avg measured": d.s/N, "TP": d.TP, "FP": d.FP, "FN": d.FN, "TN": d.TN}).round(2)

if __name__ == "__main__":
    print("rows", n, "failures", y.sum(), "tools", len(set(tool)), "| counted wear = real wear:", (wear_count == wear_real).all())
    fake = np.random.default_rng(0).permutation(y); jobs = []
    for seed in [42, 121, 122]:
        for fold, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(data, y), 1):
            jobs += [delayed(one_fold)(m, seed, fold, tr, te, y) for m in MODELS]
    for fold, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(data, fake), 1):
        jobs.append(delayed(one_fold)("Extra Trees", -1, fold, tr, te, fake))
    d = pd.DataFrame(sum(Parallel(n_jobs=-1)(jobs), []), columns="model mode seed fold TP FP FN TN s".split())
    pd.set_option("display.width", 200)
    main = d[d.seed == 42]
    print("\nMAIN: one 5-fold run, seed 42, all 10,000 rows tested once\n", score(main.groupby(["model", "mode"])[["TP","FP","FN","TN","s"]].sum()).to_string())
    print("\nTwo-step, each fold\n", score(main[main["mode"] == "two-step"].set_index(["model", "fold"]).sort_index()).to_string())
    print("\nOther shuffles, two-step\n", score(d[(d.seed > 0) & (d["mode"] == "two-step")].groupby(["model", "seed"])[["TP","FP","FN","TN","s"]].sum()).to_string())
    print("\nCheck: shuffled labels\n", score(d[(d.seed < 0)].groupby("mode")[["TP","FP","FN","TN","s"]].sum()).to_string())
