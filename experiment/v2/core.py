import pandas as pd,numpy as np,warnings; warnings.filterwarnings('ignore')
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score
import os; R=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','..',''); S=['air','proc','speed','torque','wear']
MASK=np.array([[1,1,1,0,0],[0,0,1,1,0],[0,0,0,1,1]],bool); COST=np.array([3,2,2])
REQ={'Heat Dissipation Failure':0,'Power Failure':1,'Overstrain Failure':2,'Tool Wear Failure':2}
def load(order='date'):
    a=pd.read_csv(R+'ai4i2020.csv',encoding='utf-8-sig'); a=a.rename(columns=dict(zip(a.columns[3:8],S)))
    p=pd.read_csv(R+'AI4I-PMDI.csv',encoding='utf-8-sig')
    d=a[['UDI','Type']+S].merge(p[['UDI','Date','System','Diagnostic']],on='UDI',validate='1:1')
    d['t']=pd.to_datetime(d.Date,dayfirst=True)
    d=d.sort_values(['System','t','UDI'] if order=='date' else ['System','UDI']).reset_index(drop=True)
    d['y']=(d.Diagnostic!='No failure').astype(int); d['req']=d.Diagnostic.map(REQ).fillna(3).astype(int); d['det']=(d.req<3).astype(int)
    d['pos']=d.groupby('System').cumcount(); d['nreq']=d.groupby('System').req.shift(-1)
    return d
class Data:
    def __init__(s,order='date'):
        s.d=d=load(order); s.X=d[S].values.astype(float); s.y=d.y.values; s.g=d.System.values; s.pos=d.pos.values
        s.type=np.stack([(d.Type==c).values for c in 'LMH'],1).astype(float); s.req=d.req.values; s.nreq=d.nreq.values; s.det=d.det.values; s.T=s.pos.max()+1
    def folds(s,seed=2026,inner=3000):
        for k,(tv,te) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=seed).split(s.X,s.y,s.g),1):
            a,b=next(StratifiedGroupKFold(4,shuffle=True,random_state=inner+k).split(s.X[tv],s.y[tv],s.g[tv])); yield k,tv[a],tv[b],te
    def steps(s,idx):
        for t in range(s.T): 
            i=idx[s.pos[idx]==t]
            if len(i): yield t,i
    def hist(s,idx,C):
        "strictly earlier last value and age (0=previous inspection) for each row, given Controls C (indexed by row)"
        n=len(s.X); L=np.full((n,5),np.nan); A=np.full((n,5),np.nan)
        for t,i in s.steps(idx):
            if t:
                j=i-1; m=MASK[C[j]]; L[i]=np.where(m,s.X[j],L[j]); A[i]=np.where(m,0,A[j]+1)
        return L,A
def cur(D,i,c,med):
    m=MASK[c]; return np.hstack([np.where(m,D.X[i],med),(~m).astype(float),D.type[i],np.eye(3)[c]])
def hfeat(L,A,med):
    miss=np.isnan(L); return np.hstack([np.where(miss,med,L),miss.astype(float),np.log1p(np.where(miss,0,A))])
def thr(sc,fpr=.01):
    s=np.sort(sc)[::-1]; k=int(np.floor(fpr*len(s))); return np.nextafter(s[k],np.inf)   # at most k normals alarm
