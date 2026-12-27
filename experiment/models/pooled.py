"Machine bootstrap of candidate minus XGBoost over all repeats in the given files. usage: pooled.py A.pkl,B.pkl"
import sys,pickle,numpy as np,pandas as pd,os; R=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','..')
a=pd.read_csv(R+'/ai4i2020.csv',encoding='utf-8-sig'); p=pd.read_csv(R+'/AI4I-PMDI.csv',encoding='utf-8-sig'); d=a[['UDI','Machine failure']].merge(p[['UDI','Date','System']],on='UDI'); d['Date']=pd.to_datetime(d.Date,dayfirst=True); d=d.sort_values(['System','Date','UDI']).reset_index(drop=True); y=d['Machine failure'].values==1; g=d.System.values; G=np.unique(g)
O=sum([pickle.load(open(f,'rb')) for f in sys.argv[1].split(',')],[]); I=np.random.default_rng(0).integers(0,len(G),(10000,len(G)))
for f in(.005,.01,.02):
    for m in dict.fromkeys(o[0] for o in O):
        if m=='XGBoost': continue
        v=np.zeros(len(y)); k=len({(o[1]) for o in O})
        for o in O:
            if o[0] in(m,'XGBoost'): v[o[3]]+=(1 if o[0]==m else -1)*o[6][f]
        v/=k; F=np.array([v[(g==u)&y].sum() for u in G]); W=np.array([v[(g==u)&~y].sum() for u in G]); q=np.zeros(len(y),bool); q[np.concatenate([o[3] for o in O[:]])]=True; n=np.array([((g==u)&y&q).sum() for u in G]); b=100*F[I].sum(1)/n[I].sum(1); w=W[I].sum(1)
        print(f'limit {f*100:g}%  {m:32s} recall {100*F.sum()/n.sum():+.2f} points [{np.percentile(b,2.5):+.2f}, {np.percentile(b,97.5):+.2f}]  wrong alarms {W.sum():+.1f} [{np.percentile(w,2.5):+.1f}, {np.percentile(w,97.5):+.1f}]')
