"""Confidence checks for the final notebook (Extra Trees). usage, from the repo root: python experiment/models/confidence_checks.py main|shuffle"""
import json,re,sys
import numpy as np,pandas as pd
from joblib import Parallel,delayed
from sklearn.model_selection import StratifiedGroupKFold
g={}
for c in json.load(open('master_code/COLAB_FINAL.ipynb'))['cells']:
    s=''.join(c['source'])
    if c['cell_type']=='code' and re.search(r'BLOCK [1-6]:',s): exec(re.sub(r'^!pip.*$|^run\(.*$','',s,flags=re.M),g)
df,n=g['df'],g['n']
def folds(seeds): return [(s,k,a,b) for s in seeds for k,(a,b) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=s).split(np.zeros(n),g['any_fail'],g['machine']),1)]
def one(s,k,tr,te):
    m=g['train'](g['et_model'],tr); l1,l2=g['find_limits'](g['et_model'],tr,k); r,p,sn=g['inspect'](m,te,l1); return s,r,p>l2,sn
if sys.argv[1]=='main':
    out=Parallel(n_jobs=3)(delayed(one)(*f) for f in folds([121,122,123,124,125]))
    rec=[100*(a&(g['target'][r]==1)).sum()/(g['target'][r]==1).sum() for s,r,a,_ in out]
    print('recall over 25 tests: mean %.1f min %.1f max %.1f sd %.1f'%(np.mean(rec),min(rec),max(rec),np.std(rec)))
    C=df[['TWF','HDF','PWF','OSF']].values; main=C[:,1:].any(1); only=C[:,0].astype(bool)&~main; none=~C.any(1); t=g['target']==1
    for nm,q in [('heat/power/overstrain',main),('only tool wear',only),('no listed cause',none)]:
        print(nm,'total',(t&q&(g['visit']>0)).sum(),'caught',sum((a&(t&q)[r]).sum() for s,r,a,_ in out)/5)
    # known formulas, no learning, all sensors
    v=g['visit']>0; gap=g['process']-g['air']; P=g['torque']*g['speed']*2*np.pi/60; lim=np.array([11000,12000,13000])[g['ptype'].astype(int)]
    rule=((gap<8.6)&(g['speed']<1380))|(P<3500)|(P>9000)|(g['torque']*g['wear']>lim)
    print('rules: caught',(rule&t&v).sum(),'of',(t&v).sum(),'wrong',(rule&~t&v).sum())
else:
    q=np.random.default_rng(5).permutation(n); g['target']=g['target'][q]; g['any_fail']=g['any_fail'][q]
    out=Parallel(n_jobs=1)(delayed(one)(*f) for f in folds([121]))
    t=g['target']==1; tp=sum((a&t[r]).sum() for s,r,a,_ in out); f=sum(t[r].sum() for s,r,a,_ in out); al=sum(a.sum() for s,r,a,_ in out)
    print('shuffled labels: caught',tp,'of',f,'recall %.1f'%(100*tp/f),'alarms',al)
