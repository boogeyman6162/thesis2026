"""Main v2 design, but with Air and Process as two separate columns instead of Gap.
Everything else (model, two-step rule, limits, splits, label) is taken from the main notebook.
usage: python two_temps_pairs.py gap|two|two_diff|two_plain|two_only_diff [all5]"""
import ast, json, re, sys, os
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline, FeatureUnion
from sklearn.preprocessing import PolynomialFeatures, FunctionTransformer

kind, all5 = sys.argv[1], "all5" in sys.argv
seeds = [int(s) for s in os.environ.get("SEEDS", "121,122,123,124,125").split(",")]
here = os.path.dirname(os.path.abspath(__file__))
g = {}
for c in json.load(open(os.path.join(here, "../../master_code/COLAB_MAIN_two_step_v2.ipynb")))["cells"]:
    src = "".join(c["source"])
    if c["cell_type"] == "code" and re.search(r"BLOCK [1-5]:", src):
        src = re.sub(r"^!pip.*$|^run\(.*$", "", src, flags=re.M)
        exec(compile(ast.parse(src), "nb", "exec"), g)

def two(rows, full, last):
    if full:
        a, p, w = g["air"][rows], g["process"][rows], g["wear"][rows]
    else:
        a = np.where(last >= 0, g["air"][last], np.nan)
        p = np.where(last >= 0, g["process"][last], np.nan)
        w = g["wear_count"][rows]
    return np.column_stack([g["ptype"][rows], g["speed"][rows], g["torque"][rows], w, a, p])

def differences(X):          # every pair of columns subtracted, none picked by hand
    i, j = np.triu_indices(X.shape[1], 1)
    return X[:, j] - X[:, i]

if kind != "gap":
    g["get_features"] = two
model = g["et_model"]
if kind == "two_diff":
    def model():
        return make_pipeline(SimpleImputer(strategy="median"),
            FeatureUnion([("pairs", PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)),
                          ("diff", FunctionTransformer(differences))]),
            ExtraTreesClassifier(n_estimators=150, min_samples_leaf=2, max_features=None, n_jobs=1, random_state=1))

if kind in ("two_plain", "two_only_diff"):      # no pairs at all / only the subtractions
    def model():
        steps = [SimpleImputer(strategy="median")]
        if kind == "two_only_diff":
            steps.append(FeatureUnion([("raw", FunctionTransformer()), ("diff", FunctionTransformer(differences))]))
        return make_pipeline(*steps, ExtraTreesClassifier(n_estimators=150, min_samples_leaf=2, max_features=None, n_jobs=1, random_state=1))

causes = ["HDF", "OSF", "PWF", "TWF"]
def one(seed, fold, tr, te):
    m = g["train"](model, tr, all5)
    l1, l2 = g["find_limits"](model, tr, fold, all5)
    rows, risk, sensor = g["inspect"](m, te, l1, all5)
    al, f = risk > l2, g["target"][rows] == 1
    d = g["df"].iloc[rows]
    return [seed, sum(al & f), sum(al & ~f), sum(~al & f), sum(~al & ~f), sum(sensor)] + \
           [int((al & f & (d[c].values == 1)).sum()) for c in causes] + [int((f & (d[c].values == 1)).sum()) for c in causes]

jobs = [delayed(one)(s, k, tr, te) for s in seeds
        for k, (tr, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=s).split(np.zeros(g["n"]), g["any_fail"], g["machine"]), 1)]
r = pd.DataFrame(Parallel(n_jobs=int(os.environ.get("J", 4)))(jobs),
                 columns=["seed", "TP", "FP", "FN", "TN", "sensor"] + causes + ["n" + c for c in causes]).groupby("seed").sum()
t = r.TP + r.FP + r.FN + r.TN
print(f"{kind}{' all5' if all5 else ''} seeds {seeds[0]}-{seeds[-1]}: recall {(100*r.TP/(r.TP+r.FN)).mean():.2f} acc {(100*(r.TP+r.TN)/t).mean():.2f} "
      f"prec {(100*r.TP/(r.TP+r.FP)).mean():.2f} F1 {(200*r.TP/(2*r.TP+r.FP+r.FN)).mean():.2f} false alarm {(100*r.FP/(r.FP+r.TN)).mean():.2f} "
      f"wrong {r.FP.mean():.1f} caught {r.TP.mean():.1f}/{(r.TP+r.FN).mean():.0f} sensors {(r.sensor/t).mean():.2f} | "
      + " ".join(f"{c} {r[c].mean():.1f}/{r['n'+c].mean():.0f}" for c in causes)
      + " | recall per seed " + " ".join(f"{x:.1f}" for x in 100*r.TP/(r.TP+r.FN)), flush=True)
