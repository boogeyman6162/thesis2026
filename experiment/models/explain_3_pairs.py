"""SHAP and LIME for the final notebook (6 columns, 3 values made inside the model).
Seed 121, 5 folds: every failure is explained by a model that never saw its machine."""
import json, os, re, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, shap
from joblib import Parallel, delayed
from lime.lime_tabular import LimeTabularExplainer
from sklearn.model_selection import StratifiedGroupKFold
here = os.path.dirname(os.path.abspath(__file__)); g = {}
for c in json.load(open(os.path.join(here, "../../master_code/COLAB_3_pairs_9_models.ipynb")))["cells"]:
    s = "".join(c["source"])
    if c["cell_type"] == "code" and re.search(r"BLOCK [1-6]:", s):
        exec(re.sub(r"^!pip.*$|^run\(.*$", "", s, flags=re.M), g)
names = ["Type", "Speed", "Torque", "Wear", "Air", "Process"]; inner = names + ["Process-Air", "Torque*Speed", "Torque*Wear"]
full = lambda r: g["get_features"](r, True, r)

def fold(k, tr, te):
    m = g["train"](g["et_model"], tr, False); F = lambda x: m.predict_proba(x)[:, 1]
    r = te[(g["target"][te] == 1) & (g["visit"][te] > 0)]; X = full(r)
    bg = full(np.random.default_rng(k).choice(tr, 60, replace=False))
    v = shap.Explainer(F, bg, seed=0)(X)
    err = np.abs(v.values.sum(1) + v.base_values - F(X)).max()
    w = shap.TreeExplainer(m[-1]).shap_values(m[:-1].transform(X)); w = w[..., 1] if np.ndim(w) == 3 else w[1]
    L = LimeTabularExplainer(full(tr), feature_names=names, categorical_features=[0], random_state=0)
    pick = np.random.default_rng(k).choice(len(r), 6, replace=False)
    e = [L.explain_instance(X[i], m.predict_proba, num_features=6, num_samples=3000) for i in pick]
    same = [int(re.search("Type|Speed|Torque|Wear|Air|Process", x.as_list()[0][0]).group() == names[np.abs(v.values[i]).argmax()]) for x, i in zip(e, pick)]
    return r, v.values, w, err, [x.score for x in e], same

out = Parallel(n_jobs=4)(delayed(fold)(k, *f) for k, f in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=121)
      .split(np.zeros(g["n"]), g["any_fail"], g["machine"])))
r, v, w = (np.concatenate([o[i] for o in out]) for i in range(3)); d = g["df"].iloc[r]
print("failures explained", len(r), "| SHAP sum check, largest error", round(max(o[3] for o in out), 6))
rows = {"all": np.ones(len(r), bool), **{c: d[c].values == 1 for c in ["HDF", "PWF", "OSF", "TWF"]}}
print("\nSHAP on the 6 matrix columns, mean |value|")
print(pd.DataFrame({f"{c} ({k.sum()})": np.abs(v[k]).mean(0) for c, k in rows.items()}, names).round(3).to_string())
print("\nSHAP on the 9 values inside the model, mean |value|")
print(pd.DataFrame({f"{c} ({k.sum()})": np.abs(w[k]).mean(0) for c, k in rows.items()}, inner).round(3).to_string())
s = np.concatenate([o[4] for o in out]); t = np.concatenate([o[5] for o in out])
print(f"\nLIME on {len(s)} failures: fit R2 mean {s.mean():.2f}, range {s.min():.2f}-{s.max():.2f}; same top column as SHAP in {t.sum()} of {len(t)}")
k = np.where(d.UDI.values == 8027)[0][0]
print("UDI 8027 SHAP on 6 columns:", dict(zip(names, v[k].round(3).tolist()))); print("UDI 8027 SHAP on 9 values:", dict(zip(inner, w[k].round(3).tolist())))
