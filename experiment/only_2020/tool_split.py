"""Final notebook method (Random Forest), but all rows of one tool stay on one side of every split."""
import json
nb = json.load(open('master_code/COLAB_2020_FINAL.ipynb'))
c = [''.join(x['source']) for x in nb['cells'] if x['cell_type'] == 'code']
src = '\n'.join(c[:6]).replace('run("Random Forest", rf_model)', '').replace('StratifiedKFold', 'StratifiedGroupKFold')
a, b = 'kf.split(tr, target[tr])', 'kf.split(data, target)'
assert a in src and b in src
exec(src.replace(a, 'kf.split(tr, target[tr], tool.values[tr])').replace(b, 'kf.split(data, target, tool.values)'))
print('tools:', tool.nunique())
for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=121).split(data, target, tool.values):
    print('train', len(tr), 'test', len(te), 'shared tools', len(set(tool[tr]) & set(tool[te])))
run('Random Forest, tool split', rf_model)
