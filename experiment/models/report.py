"usage: report.py OUT.pkl [reference]  -> recall etc. on the AI4I 2020 label, sorted by mean recall over the 0.5/1/2% limits"
import sys,pickle,numpy as np,pandas as pd,os; R=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','..'); pd.set_option('display.width',250)
a=pd.read_csv(R+'/ai4i2020.csv',encoding='utf-8-sig'); p=pd.read_csv(R+'/AI4I-PMDI.csv',encoding='utf-8-sig'); d=a[['UDI','Machine failure']].merge(p[['UDI','Date','System']],on='UDI'); d['Date']=pd.to_datetime(d.Date,dayfirst=True); d=d.sort_values(['System','Date','UDI']).reset_index(drop=True); y=d['Machine failure'].values==1; g=d.System.values
from sklearn.metrics import average_precision_score as ap
O=sum([pickle.load(open(f,'rb')) for f in sys.argv[1].split(',')],[]); ref=sys.argv[2] if len(sys.argv)>2 else 'XGBoost'; r=[]; H={}
for m in dict.fromkeys(o[0] for o in O):
    for s in sorted({o[1] for o in O}):
        w=[o for o in O if o[0]==m and o[1]==s]; assert len(w)==5,(m,s,len(w)); q=np.concatenate([o[3] for o in w]); assert len(set(q))==9880; t=y[q]; e=dict(model=m,AP=100*np.mean([ap(y[o[3]],o[4]) for o in w]),sensors=np.concatenate([o[5] for o in w]).mean())
        for f in(.005,.01,.02):
            al=np.concatenate([o[6][f] for o in w]); e[f'rec{f*100:g}']=al[t].mean()*100
            if f==.01: e.update(acc=(al==t).mean()*100,FPR=al[~t].mean()*100,prec=t[al].mean()*100,caught=(al&t).sum(),wrong=(al&~t).sum()); H.setdefault(m,[]).append(pd.Series(al[t].astype(float),index=q[t]))
        r.append(e)
T=pd.DataFrame(r).groupby('model',sort=False).mean(); T.insert(0,'mean_recall',T[['rec0.5','rec1','rec2']].mean(axis=1)); M={m:pd.concat(h,axis=1).mean(axis=1) for m,h in H.items()}
if ref in M:
    ix=M[ref].index; gr=g[ix]; G=np.unique(gr); I=np.random.default_rng(0).integers(0,len(G),(10000,len(G))); n=np.array([(gr==k).sum() for k in G])[I].sum(1); c=[]
    for m in T.index: v=(M[m].loc[ix]-M[ref]).values; b=np.array([v[gr==k].sum() for k in G])[I].sum(1)/n*100; c.append('%+.1f [%.1f, %.1f]'%(100*v.mean(),*np.percentile(b,[2.5,97.5])))
    T['rec1 minus '+ref]=c
print(T.sort_values('mean_recall',ascending=False).round(2).to_string())
