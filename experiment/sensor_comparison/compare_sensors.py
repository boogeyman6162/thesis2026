"""Extra Trees: only 2 sensors vs two-step vs always 5 sensors (same splits, same alarm rule).
usage: python compare_sensors.py <folder with the two csv files>"""
import json, os, sys
here = os.path.dirname(os.path.abspath(__file__))
nb = json.load(open(os.path.join(here, '../../master_code/COLAB_FINAL.ipynb')))
cells = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
os.chdir(sys.argv[1])
src = '\n'.join(cells[:6]).replace('!pip', '#pip').replace('run("Extra Trees", et_model)', '')
exec(src)

def fit(kind, rows):
    if kind == 'both': return train(et_model, rows)
    X = get_features(rows, kind == 'full', train_last[rows])
    if kind == 'two':  X[:, 4:] = 0          # temperature never known
    return et_model().fit(X, target[rows])

def rand_follow(model, rows, rng):           # same 10% follow-up budget, but picked at random
    rows = np.sort(rows); rows = rows[visit[rows] > 0]
    pick = rng.random(len(rows)) < 0.10
    last = rows - visit[rows]; cur = {}
    for i, r in enumerate(rows):
        last[i] = cur.get(machine[r], last[i])
        if pick[i]: cur[machine[r]] = r
    risk = np.where(pick, get_risk(model, get_features(rows, True, last)), get_risk(model, get_features(rows, False, last)))
    return rows, risk, np.where(pick, 5, 2)

def look(mode, model, rows, lim, rng):
    if mode == 'two-step': return inspect(model, rows, lim)
    if mode == 'random': return rand_follow(model, rows, rng)
    if mode == '2 same model': return inspect(model, rows, None)
    rows = np.sort(rows); rows = rows[visit[rows] > 0]
    X = get_features(rows, mode.startswith('5'), rows - visit[rows])
    if mode == '2 own model': X[:, 4:] = 0
    return rows, get_risk(model, X), np.full(len(rows), 5 if mode.startswith('5') else 2)

MODES = {'2 own model': 'two', '2 same model': 'both', 'random': 'both', 'two-step': 'both', '5 same model': 'both', '5 own model': 'full'}

def job(seed, fold, tr, te):
    kf = StratifiedGroupKFold(4, shuffle=True, random_state=3000 + fold)
    inner = [(tr[a], tr[b]) for a, b in kf.split(tr, any_fail[tr], machine[tr])]
    ms = {k: ([fit(k, a) for a, b in inner], fit(k, tr)) for k in ('both', 'two', 'full')}
    out = []
    for mode, k in MODES.items():
        rng = np.random.default_rng([seed, fold]); parts, final = ms[k]; lim = None
        if mode == 'two-step':
            lim = np.quantile(np.concatenate([inspect(m, b, None)[1] for m, (a, b) in zip(parts, inner)]), .90)
        normal = []
        for m, (a, b) in zip(parts, inner):
            q, r, _ = look(mode, m, b, lim, rng); normal.extend(r[any_fail[q] == 0])
        normal = sorted(normal, reverse=True); lim2 = normal[int(.01 * len(normal))]
        q, r, s = look(mode, final, te, lim, rng)
        out.append(pd.DataFrame(dict(mode=mode, seed=seed, row=q, machine=machine[q], y=target[q], alarm=(r > lim2).astype(int), sensor=s)))
    return pd.concat(out)

jobs = []
for seed in range(121, 126):
    kf = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
    for fold, (tr, te) in enumerate(kf.split(np.zeros(n), any_fail, machine), 1):
        jobs.append(delayed(job)(seed, fold, tr, te))
d = pd.concat(Parallel(n_jobs=-1)(jobs))
d['TP'] = d.y * d.alarm; d['FP'] = (1 - d.y) * d.alarm

def score(g):
    P = g.y.sum(); N = len(g) - P; tp = g.TP.sum(); fp = g.FP.sum()
    return pd.Series({'sensors': g.sensor.mean(), 'recall': 100*tp/P, 'accuracy': 100*(tp+N-fp)/len(g), 'precision': 100*tp/(tp+fp),
                      'f1': 200*tp/(P+tp+fp), 'false_alarm': 100*fp/N, 'caught': tp, 'wrong': fp})
print(d.groupby(['mode', 'seed']).apply(score, include_groups=False).groupby('mode').mean().loc[list(MODES)].round(2).to_string())

# difference in recall, 95% interval from resampling the 120 machines
tp = d.groupby(['machine', 'mode']).TP.sum().unstack(); P = d[d['mode'] == 'two-step'].groupby('machine').y.sum()
rng = np.random.default_rng(0); ix = rng.integers(0, len(P), (5000, len(P)))
for mode in MODES:
    if mode == 'two-step': continue
    df_ = (tp['two-step'] - tp[mode]).values
    b = 100 * df_[ix].sum(1) / P.values[ix].sum(1)
    print(f"two-step minus {mode:13s}: {100*df_.sum()/P.sum():+.2f}  95% [{np.quantile(b,.025):+.2f}, {np.quantile(b,.975):+.2f}]")
