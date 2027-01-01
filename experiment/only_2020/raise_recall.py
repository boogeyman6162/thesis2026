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

from sklearn.ensemble import RandomForestClassifier
def E(**k): return ExtraTreesClassifier(**{**dict(n_estimators=150,min_samples_leaf=2,max_features=None,n_jobs=1,random_state=1),**k})
def Rf(**k): return RandomForestClassifier(**{**dict(n_estimators=150,min_samples_leaf=2,max_features=None,n_jobs=1,random_state=1),**k})
VAR={'ET now':[E()],'ET leaf1':[E(min_samples_leaf=1)],'ET leaf4':[E(min_samples_leaf=4)],'ET weight5':[E(class_weight={0:1,1:5})],'ET weight30':[E(class_weight={0:1,1:30})],
'RF mf3':[Rf(max_features=3)],'RF all':[Rf()],'ET+RF':[E(),Rf(max_features=3)],'ET wt30 leaf5':[E(class_weight={0:1,1:30},min_samples_leaf=5)]}
CUR=[None]
def fit(r):
    from sklearn.base import clone
    X=add(np.vstack([view(r,train_last[r],False),view(r,train_last[r],True)]));Y=np.r_[y[r],y[r]]
    cs=[clone(c).fit(X,Y) for c in VAR[CUR[0]]];off,F,T,L,R,V,roots=0,[],[],[],[],[],[]
    for c in cs:
        for e in c.estimators_:
            t=e.tree_;roots.append(off);F.append(t.feature);T.append(t.threshold)
            L.append(t.children_left+off);R.append(t.children_right+off);V.append(t.value[:,0,1]/t.value[:,0].sum(1));off+=t.node_count
    class M:
        def predict_proba(s,Z): return np.mean([c.predict_proba(Z) for c in cs],axis=0)
    return M(),(np.array(roots),)+tuple(np.concatenate(q) for q in(F,T,L,R,V))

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

BUD=[.01,.0125,.015,.02,.03];SUS=[.10,.15,.20]
def prep(k,tr,te):
    c,f=fit(tr);inner=folds(4,3000+k,tr);fs,wh,s1=[],np.zeros(n,int),np.zeros(n)
    for j,(a,b) in enumerate(inner):
        ci,fi=fit(a);fs.append(fi);wh[b]=j;s1[b]=ci.predict_proba(add(view(b,train_last[b],False)))[:,1]
    r=np.sort(tr);r=r[r>0];l1={};l2={}
    for q in SUS+['5']:
        l1[q]=0 if q=='5' else np.quantile(s1[tr],1-q)
        v=np.sort(go(r,wh[r],fs,[l1[q]]*4,5 if q=='5' else 1)[0][y[r]==0])[::-1]
        for B in BUD:l2[q,B]=v[int(B*len(v))]
    return f,l1,l2,te
def rep(var,seed):
    CUR[0]=var;P=[prep(k,a,b) for k,(a,b) in enumerate(folds(5,seed,np.arange(n)),1)];wh=np.zeros(n,int)
    for k,p in enumerate(P):wh[p[3]]=k
    r=np.arange(1,n);out=[];Y=y[r]==1
    for q in SUS+['5']:
        risk,sen=go(r,wh[r],[p[0] for p in P],[p[1][q] for p in P],5 if q=='5' else 1)
        for B in BUD:
            al=risk>np.array([p[2][q,B] for p in P])[wh[r]];tp=(al&Y).sum();fp=(al&~Y).sum()
            out.append(dict(var=var,susp=str(q),budget=100*B,seed=seed,sensors=sen.mean(),recall=100*tp/339,fa=100*fp/(~Y).sum(),acc=100*(al==Y).mean(),prec=100*tp/(tp+fp),f1=200*tp/(339+tp+fp),caught=tp,wrong=fp,TWF=al[df.TWF.values[r]==1].sum()))
    return out
if __name__=='__main__':
    seeds=eval(sys.argv[3]);vs=sys.argv[4].split(',') if len(sys.argv)>4 else list(VAR)
    d=pd.DataFrame(sum(Parallel(4)(delayed(rep)(v,s) for s in seeds for v in vs),[]));d.to_csv(sys.argv[5] if len(sys.argv)>5 else 'x.csv',index=False)
    g=d.groupby(['var','susp','budget']).mean().drop(columns='seed').round(2);pd.set_option('display.width',200)
    print(g.to_string() if len(vs)<4 else g[g.index.get_level_values('budget').isin([1.0,1.25,2.0])&(g.index.get_level_values('susp')!='0.2')].to_string())
