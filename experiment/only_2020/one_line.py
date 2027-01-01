"""AI4I 2020 only, one production line: all 5 sensors on row 1, then the two-step rule on the other 9,999 rows.
Every row is scored by a model that did not train on it. usage: one_line.py <known|unknown tool change> <rows|blocks split>"""
import sys
import numpy as np, pandas as pd
from numba import njit
from joblib import Parallel, delayed
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import StratifiedKFold, KFold
change, split = sys.argv[1:3]
df = pd.read_csv('ai4i2020.csv', encoding='utf-8-sig'); n = len(df)
y = df['Machine failure'].values
air, process, speed, torque, wear = df.iloc[:, 3:8].values.astype(float).T
typ = df.Type.map({'L': 0, 'M': 1, 'H': 2}).values.astype(float)
minute = df.Type.map({'L': 2, 'M': 3, 'H': 5}).values.astype(float)
done = np.r_[0, np.cumsum(minute)[:-1]]              # minutes of cutting before each row
known = change == 'known'                            # known: the count restarts when a new tool is fitted

def view(r, last, full):
    w = wear[r] if full or known else wear[last] + done[r] - done[last]
    s = r if full else last
    return np.column_stack([typ[r], speed[r], torque[r], w, air[s], process[s]])
def add(X): return np.column_stack([X, X[:, 5]-X[:, 4], X[:, 2]*X[:, 1], X[:, 2]*X[:, 3]])

m = np.random.default_rng(1).random(n) < .15; m[0] = True
train_last = pd.Series(np.arange(n)).where(m).ffill().shift().fillna(0).astype(int).values

def fit(r):
    X = np.vstack([view(r, train_last[r], False), view(r, train_last[r], True)])
    c = ExtraTreesClassifier(150, min_samples_leaf=2, max_features=None, n_jobs=1, random_state=1).fit(add(X), np.r_[y[r], y[r]])
    off, F, T, L, R, V, roots = 0, [], [], [], [], [], []
    for e in c.estimators_:
        t = e.tree_; roots.append(off); F.append(t.feature); T.append(t.threshold)
        L.append(t.children_left+off); R.append(t.children_right+off); V.append(t.value[:, 0, 1]/t.value[:, 0].sum(1)); off += t.node_count
    return c, (np.array(roots),)+tuple(np.concatenate(a) for a in (F, T, L, R, V))

@njit
def score(x, roots, F, T, L, R, V):
    s = 0.
    for k in roots:
        while F[k] >= 0: k = L[k] if np.float32(x[F[k]]) <= T[k] else R[k]
        s += V[k]
    return s/len(roots)
@njit
def one(r, s, w, f, typ, speed, torque, air, process):
    a = air[s]; p = process[s]
    return score(np.array([typ[r], speed[r], torque[r], w, a, p, p-a, torque[r]*speed[r], torque[r]*w]), *f)
@njit
def walk(rows, which, forests, lim, mode, known, wear, done, typ, speed, torque, air, process):
    risk = np.zeros(len(rows)); sensor = np.full(len(rows), 2); last = 0          # row 0 is fully measured
    for i in range(len(rows)):
        r = rows[i]; f = forests[which[i]]
        w = wear[r] if known else wear[last]+done[r]-done[last]
        risk[i] = one(r, last, w, f, typ, speed, torque, air, process)
        if mode == 5 or (mode == 1 and risk[i] > lim[which[i]]):
            risk[i] = one(r, r, wear[r], f, typ, speed, torque, air, process); sensor[i] = 5; last = r
    return risk, sensor
def go(rows, which, fs, lim, mode): return walk(rows, which, tuple(fs), np.asarray(lim, float), mode, known, wear, done, typ, speed, torque, air, process)

def folds(k, rs, r):
    if split == 'rows': return [(r[a], r[b]) for a, b in StratifiedKFold(k, shuffle=True, random_state=rs).split(r, y[r])]
    return [(r[a], r[b]) for a, b in KFold(k).split(r)]   # long unbroken stretches
MODES = {'2 sensors': 2, 'two-step': 1, '5 sensors': 5}
def prepare(seed, k, tr, te):
    c, f = fit(tr); q = te[te > 0][:300]
    assert np.allclose(c.predict_proba(add(view(q, train_last[q], True)))[:, 1], [one(r, r, wear[r], f, typ, speed, torque, air, process) for r in q])
    inner = folds(4, 3000+k, tr); fs, which, s1 = [], np.zeros(n, int), np.zeros(n)
    for j, (a, b) in enumerate(inner):
        ci, fi = fit(a); fs.append(fi); which[b] = j; s1[b] = ci.predict_proba(add(view(b, train_last[b], False)))[:, 1]
    l1 = np.quantile(s1[tr], .90); l2 = {}; r = np.sort(tr); r = r[r > 0]
    for name, mode in MODES.items():
        risk, _ = go(r, which[r], fs, [l1]*4, mode); v = np.sort(risk[y[r] == 0])[::-1]; l2[name] = v[int(.01*len(v))]
    return f, l1, l2, te
def repeat(seed):
    P = [prepare(seed, k, tr, te) for k, (tr, te) in enumerate(folds(5, seed, np.arange(n)), 1)]
    which = np.zeros(n, int)
    for k, p in enumerate(P): which[p[3]] = k
    r = np.arange(1, n); out = []
    for name, mode in MODES.items():
        risk, sensor = go(r, which[r], [p[0] for p in P], [p[1] for p in P], mode)
        al = risk > np.array([p[2][name] for p in P])[which[r]]; Y = y[r] == 1
        tp, fp = (al & Y).sum(), (al & ~Y).sum()
        o = dict(mode=name, seed=seed, sensors=sensor.mean(), recall=100*tp/Y.sum(), acc=100*(al == Y).mean(), prec=100*tp/(tp+fp), f1=200*tp/(Y.sum()+tp+fp), fa=100*fp/(~Y).sum(), caught=tp, wrong=fp, fails=Y.sum())
        for c in ['TWF', 'HDF', 'PWF', 'OSF']: o[c] = 100*al[df[c].values[r] == 1].mean()
        out.append(o)
    return out
seeds = range(121, 126) if split == 'rows' else [0]
d = pd.DataFrame(sum(Parallel(n_jobs=2)(delayed(repeat)(s) for s in seeds), []))
print('###', 'tool change', change, '| split', split)
print(d.groupby('mode').mean().drop(columns='seed').loc[list(MODES)].round(2).to_string())
print(d[d['mode'] == 'two-step'][['seed', 'sensors', 'recall', 'fa']].round(2).to_string(index=False))
