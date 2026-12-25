NT=100
from data_utils import *; from xgboost import XGBClassifier; from joblib import Parallel,delayed
def F(D,i,c,L,A,phys=True,hist=True):
    m=MASK[c]; N=np.where(m,D.X[i],np.nan); o=[N,D.type[i],np.eye(3)[c]]
    H=L if hist else np.full(L.shape,np.nan)
    if hist: o+=[L,A]
    if phys:
        z=np.where(m,N,H); air,pr,w=z[:,0],z[:,1],z[:,4]; sp,tq=N[:,2],N[:,3]    # slow sensors may come from history, fast ones never
        o+=[np.c_[pr-air,tq*sp*2*np.pi/60,tq*w,w]]
    return np.hstack(o)
def mk(kind,sd=2026):
    if kind=='rf': return RandomForestClassifier(NT,min_samples_leaf=2,max_features='sqrt',max_samples=.5,class_weight='balanced_subsample',random_state=sd,n_jobs=1)
    return XGBClassifier(n_estimators=300,max_depth=4,learning_rate=.05,subsample=.8,colsample_bytree=.8,n_jobs=1,random_state=sd,eval_metric='logloss')
def rsched(D,seed,mixed=True):
    g=np.random.default_rng(seed); n=len(D.X)
    if not mixed: return g.integers(0,3,n)
    W=g.dirichlet([1,1.5,1],D.g.max()+1); u=g.random(n)[:,None]; return (u>np.cumsum(W[D.g],1)).sum(1).clip(0,2)
def traindet(D,tr,kind,phys,hist,seeds=(1,2,3)):
    X,Y=[],[]
    for sd in seeds if hist else (1,):
        L,A=D.hist(tr,rsched(D,sd))
        for c in range(3): X.append(F(D,tr,np.full(len(tr),c),L[tr],A[tr],phys,hist)); Y.append(D.y[tr])
    return mk(kind).fit(np.vstack(X),np.concatenate(Y))
def refresh(D,na,nc):
    "B by default; A if temperatures not read for na inspections, C if wear not read for nc"
    C=np.zeros(len(D.X),int); 
    ages={0:0,2:99}
    for i in range(len(C)):
        if D.pos[i]==0: aa,ac=0,99; continue
        if ac>=nc: C[i]=2
        elif aa>=na: C[i]=0
        else: C[i]=1
        aa=0 if C[i]==0 else aa+1; ac=0 if C[i]==2 else ac+1
    return C
def ev(D,det,C,idx,phys,hist):
    L,A=D.hist(idx,C); q=idx[D.pos[idx]>0]; return q,C[q],det.predict_proba(F(D,q,C[q],L[q],A[q],phys,hist))[:,1]
def summ(D,parts,fpr=.01):
    tp=[];fp=[];r=[]
    for q,c,s,th in parts: a=s>=th; r.append(np.c_[D.y[q],D.req[q],a,c,D.det[q]])
    r=np.vstack(r); m=r[:,4]==1
    return dict(rec=r[m,2].mean(),allrec=r[r[:,0]==1,2].mean(),fpr=r[r[:,0]==0,2].mean(),acc=(r[:,0]==r[:,2]).mean(),cov=(r[m,1]==r[m,3]).mean(),sens=COST[r[:,3].astype(int)].mean())
