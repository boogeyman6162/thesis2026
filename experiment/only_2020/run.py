import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
d=pd.read_csv('ai4i2020.csv',encoding='utf-8-sig').sort_values('UDI').reset_index(drop=True)
n=len(d); y=d['Machine failure'].values
A=np.column_stack([d.Type.map(dict(L=0,M=1,H=2)),d.iloc[:,5],d.iloc[:,6],d.iloc[:,7],d.iloc[:,3],d.iloc[:,4]]).astype(float)
print(list(d.columns[3:8]))
mi=d.Type.map(dict(L=2,M=3,H=5)); tool=(d.iloc[:,7].diff()<0).cumsum()
wc=(mi.groupby(tool).cumsum()-mi).values.astype(float); print('counted wear == real wear',(wc==A[:,3]).mean(),'tools',tool.nunique())
def view(rows,full,last):
    X=A[rows].copy()
    if not full: X[:,3]=wc[rows]; X[:,4:]=A[last,4:]
    return np.column_stack([X,X[:,5]-X[:,4],X[:,2]*X[:,1],X[:,2]*X[:,3]])
mk=dict(ET=lambda:ExtraTreesClassifier(150,min_samples_leaf=2,max_features=None,random_state=1),
        RF=lambda:RandomForestClassifier(150,min_samples_leaf=5,random_state=1))
def fit(k,tr):
    tr=np.sort(tr); m=np.zeros(n,bool); m[tr]=np.random.default_rng(1).random(len(tr))<.15; m[0]=True
    last=pd.Series(np.where(m,np.arange(n),np.nan)).ffill().shift().fillna(0).astype(int).values[tr]
    return mk[k]().fit(np.vstack([view(tr,False,last),view(tr,True,last)]),np.r_[y[tr],y[tr]])
P=lambda m,X:m.predict_proba(X)[:,1]
def go(m,rows,lim,mode):       # first inspection: everything measured
    full=P(m,view(rows,True,rows)); N=len(rows)
    if mode=='all5': return full,np.full(N,5)
    r=P(m,view(rows,False,np.full(N,rows[0]))); s=np.full(N,2); r[0]=full[0]; s[0]=5
    if mode=='two': return r,s
    i=1; last=rows[0]
    while i<N:
        j=min(i+25,N); q=P(m,view(rows[i:j],False,np.full(j-i,last))); h=np.where(q>lim)[0]
        if len(h)==0: r[i:j]=q; i=j; continue
        k=h[0]; r[i:i+k]=q[:k]; i+=k; r[i]=full[i]; s[i]=5; last=rows[i]; i+=1
    return r,s
def job(k,split,seed):
    if split=='random': tr,te=train_test_split(np.arange(n),test_size=2000,stratify=y,random_state=seed)
    else: tr,te=np.arange(8000),np.arange(8000,n)
    tr,te=np.sort(tr),np.sort(te); parts=[]
    for a,b in StratifiedKFold(4,shuffle=True,random_state=seed).split(tr,y[tr]): parts.append((fit(k,tr[a]),tr[b]))
    m=fit(k,tr); lim=np.quantile(np.concatenate([go(p,b,0,'two')[0] for p,b in parts]),.9); out=[]
    for mode in ('two','step','all5'):
        nr=np.sort(np.concatenate([go(p,b,lim,mode)[0][y[b]==0] for p,b in parts]))[::-1]; L=nr[int(.01*len(nr))]
        r,s=go(m,te,lim,mode); al=r>L; f=y[te]==1; tp=(al&f).sum(); fp=(al&~f).sum(); F=f.sum()
        out.append(dict(split=split,model=k,mode=mode,seed=seed,failures=F,TP=tp,FP=fp,recall=100*tp/F,acc=100*(tp+(~f).sum()-fp)/len(te),prec=100*tp/(tp+fp),f1=200*tp/(F+tp+fp),fa=100*fp/(~f).sum(),measured=s.mean()))
    return out
J=[delayed(job)(k,'random',s) for s in [42]+list(range(1,20)) for k in mk]+[delayed(job)(k,'first8000',0) for k in mk]
R=pd.DataFrame(sum(Parallel(4)(J),[])); R.to_csv(__file__.replace('run.py','all.csv'),index=False)
g=R.groupby(['split','model','mode']); print(g.mean(numeric_only=True).drop(columns='seed').round(2).to_string())
print(R[R.split=='random'].groupby(['model','mode']).recall.describe().round(1).to_string())
print(R[(R.seed==42)].round(2).to_string())
T=d[['TWF','HDF','PWF','OSF','RNF']]; print('last 2000 causes',T[8000:].sum().to_dict(),'all',T.sum().to_dict())
