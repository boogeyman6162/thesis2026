"""Final notebook code (Random Forest, two-step), only the split changes.
usage: split_check.py tool   -> all rows of one tool stay on one side (StratifiedGroupKFold, 5 repeats)
       split_check.py block  -> 5 unbroken stretches of about 2,000 rows, whole tools (1 repeat)"""
import json, sys
import sklearn.model_selection as ms
mode = sys.argv[1]
cells = [''.join(c['source']) for c in json.load(open('master_code/COLAB_2020_FINAL.ipynb'))['cells'] if c['cell_type'] == 'code']
src = '\n'.join(cells[:6]).replace('from sklearn.model_selection import StratifiedKFold', '').replace('run("Random Forest", rf_model)', '')
src = src.replace('kf.split(tr, target[tr])', 'split(4, 3000 + fold, tr)').replace('kf.split(data, target)', 'split(5, seed, np.arange(n))')
src = '\n'.join(l for l in src.split('\n') if 'kf = StratifiedKFold' not in l)
if mode == 'block': src = src.replace('[121, 122, 123, 124, 125]', '[121]').replace('np.tile(fail, 5)', 'fail')
def split(k, seed, rows):
    g = tool.values[rows]
    if mode == 'tool': parts = ms.StratifiedGroupKFold(k, shuffle=True, random_state=seed).split(rows, target[rows], g)
    else:
        part = np.searchsorted(np.cumsum(np.bincount(g)), np.cumsum(np.bincount(g))[g] - 1e-9) * 0 + np.minimum((np.cumsum(np.bincount(g))[g] - 1) * k // len(rows), k - 1)
        parts = [(np.where(part != i)[0], np.where(part == i)[0]) for i in range(k)]
    for a, b in parts:
        assert not set(g[a]) & set(g[b])
        yield a, b
exec(src)
print('split:', mode, '| test sizes', [len(b) for a, b in split(5, 121, np.arange(n))], '| tools', tool.nunique())
run('Two-step', rf_model)
if mode == 'block': run('All 5 features', rf_model, suspicion=1)
