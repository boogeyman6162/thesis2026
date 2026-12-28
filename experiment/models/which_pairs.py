"""Which automatic products/subtractions matter in the design with separate Air and Process?
usage: python which_pairs.py importance | python which_pairs.py test <pairs> [<pairs> ...]
pairs: all, none, or a list such as P-A,TxS,TxW   (T torque, S speed, W wear, A air, P process, Y type)"""
import json, os, re, sys
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer

seeds = [int(s) for s in os.environ.get("SEEDS", "131,132,133").split(",")]
here = os.path.dirname(os.path.abspath(__file__))
g = {}
for c in json.load(open(os.path.join(here, "../../master_code/COLAB_2_temperatures_9_models.ipynb")))["cells"]:
    src = "".join(c["source"])
    if c["cell_type"] == "code" and re.search(r"BLOCK [1-5]:", src):
        exec(re.sub(r"^!pip.*$", "", src, flags=re.M), g)
L = "YSTWAP"
i, j = np.triu_indices(6, 1)
names = list(L) + [L[a] + "x" + L[b] for a, b in zip(i, j)] + [L[b] + "-" + L[a] for a, b in zip(i, j)]

def maker(pairs):
    if pairs == "all":
        keep = list(range(36))
    else:
        want = [] if pairs == "none" else pairs.split(",")
        want = [w if w in names else w[::-1] for w in want]
        keep = list(range(6)) + [names.index(w) for w in want]
    full = g["jora_banao"]
    def pick(X):
        return full(X)[:, keep]
    return lambda: make_pipeline(SimpleImputer(strategy="median"), FunctionTransformer(pick),
        ExtraTreesClassifier(n_estimators=150, min_samples_leaf=2, max_features=None, n_jobs=1, random_state=1))

folds = [(s, k, tr, te) for s in seeds for k, (tr, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=s)
         .split(np.zeros(g["n"]), g["any_fail"], g["machine"]), 1)]
causes = ["HDF", "OSF", "PWF", "TWF"]

def one(mk, seed, fold, tr, te):
    m = g["train"](mk, tr, False)
    l1, l2 = g["find_limits"](mk, tr, fold, False)
    rows, risk, _ = g["inspect"](m, te, l1, False)
    al, f, d = risk > l2, g["target"][rows] == 1, g["df"].iloc[rows]
    return [seed, sum(al & f), sum(al & ~f), sum(~al & f), sum(~al & ~f)] + \
           [int((al & f & (d[c].values == 1)).sum()) for c in causes] + [int((f & (d[c].values == 1)).sum()) for c in causes]

if sys.argv[1] == "importance":
    imp = Parallel(n_jobs=4)(delayed(lambda tr: g["train"](maker("all"), tr, False)[-1].feature_importances_)(tr) for _, _, tr, _ in folds)
    s = pd.Series(100 * np.mean(imp, 0), names).sort_values(ascending=False)
    print("share of all splits' gain (%), mean of", len(folds), "training sets"); print(s.round(1).to_string())
else:
    for pairs in sys.argv[2:]:
        r = pd.DataFrame(Parallel(n_jobs=int(os.environ.get("J", 4)))(delayed(one)(maker(pairs), *f) for f in folds),
                         columns=["seed", "TP", "FP", "FN", "TN"] + causes + ["n" + c for c in causes]).groupby("seed").sum()
        t = r.TP + r.FP + r.FN + r.TN
        print(f"{pairs} | seeds {seeds[0]}-{seeds[-1]}: recall {(100*r.TP/(r.TP+r.FN)).mean():.2f} acc {(100*(r.TP+r.TN)/t).mean():.2f} "
              f"prec {(100*r.TP/(r.TP+r.FP)).mean():.2f} F1 {(200*r.TP/(2*r.TP+r.FP+r.FN)).mean():.2f} wrong {r.FP.mean():.1f} | "
              + " ".join(f"{c} {r[c].mean():.1f}/{r['n'+c].mean():.0f}" for c in causes), flush=True)
