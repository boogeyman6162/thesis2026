from core import *; from xgboost import XGBClassifier; from joblib import Parallel,delayed; from sklearn.model_selection import GroupKFold
def prep(D):
    inc=D.type@np.array([2,3,5.]); D.cum=pd.Series(inc).groupby(D.g).cumsum().values-inc; return D   # published wear per product type
BASE=dict(ntree=300,depth=4,lr=.05,mcw=1,bag=1,phys=True,full=0,mono=False)
def F(D,i,c,L,A,P):
    m=MASK[c]; N=np.where(m,D.X[i],np.nan); z=np.where(m,N,L); cu=D.cum[i]
    j=np.where(np.isnan(A[:,4]),i,i-1-np.nan_to_num(A[:,4]).astype(int)); w=np.where(m[:,4],N[:,4],np.where(np.isnan(L[:,4]),cu,L[:,4]+cu-D.cum[j]))
    sp,tq=N[:,2],N[:,3]; ag=np.where(m[:,0],0,A[:,0]+1); o=[sp,tq,ag,w,D.type[i]]
    o+=[z[:,1]-z[:,0],tq*sp*2*np.pi/60,tq*w] if P['phys'] else [z[:,0],z[:,1]]
    return np.column_stack(o)
def full(D,i,P):
    x=D.X[i]; o=[x[:,2],x[:,3],np.zeros(len(i)),x[:,4],D.type[i]]+([x[:,1]-x[:,0],x[:,3]*x[:,2]*2*np.pi/60,x[:,3]*x[:,4]] if P['phys'] else [x[:,0],x[:,1]]); return np.column_stack(o)
class Bag:
    def __init__(s,ms): s.ms=ms
    def score(s,X): return np.mean([m.predict_proba(X)[:,1] for m in s.ms],0)
def xgb(P,X,Y,sd=1):
    kw=dict(monotone_constraints=(0,0,0,1,0,0,0,-1,0,1)) if P.get('mono') and P['phys'] else {}
    return Bag([XGBClassifier(**kw,n_estimators=P['ntree'],max_depth=P['depth'],learning_rate=P['lr'],min_child_weight=P['mcw'],subsample=.8,colsample_bytree=.8,n_jobs=1,random_state=sd+b,eval_metric='logloss').fit(X,Y) for b in range(P['bag'])])
def rs(D,seed):
    g=np.random.default_rng(seed); W=g.dirichlet([1,1.5,1],D.g.max()+1); u=g.random(len(D.X))[:,None]; return (u>np.cumsum(W[D.g],1)).sum(1).clip(0,2)
def refresh(D,na,nc):
    C=np.zeros(len(D.X),int)
    for i in range(len(C)):
        if D.pos[i]==0: aa=ac=0; continue
        C[i]=2 if ac>=nc else 0 if aa>=na else 1; aa=0 if C[i]==0 else aa+1; ac=0 if C[i]==2 else ac+1
    return C
def scheds(D,sd): return [rs(D,sd),rs(D,sd+50),refresh(D,8,999),refresh(D,20,20)]
def fitdet(D,tr,P,sd=1):
    X,Y=[],[]
    for C in scheds(D,sd):
        L,A=D.hist(tr,C)
        for c in range(3): X.append(F(D,tr,np.full(len(tr),c),L[tr],A[tr],P)); Y.append(D.y[tr])
    for _ in range(P['full']): X.append(full(D,tr,P)); Y.append(D.y[tr])
    return xgb(P,np.vstack(X),np.concatenate(Y))
def fitsch(D,tr,P,sd=1):
    X,Y=[],[]; Q={**P,'bag':1}
    for a,b in GroupKFold(3).split(tr,groups=D.g[tr]):
        a,b=tr[a],tr[b]; det=fitdet(D,a,Q,sd); sc=[];ii=[]
        for C in scheds(D,sd+7):
            L,A=D.hist(b,C); i=b[~np.isnan(D.nreq[b])]; n=i+1; st=F(D,i,C[i],L[i],A[i],P)
            for c in range(3): X.append(np.c_[st,np.eye(3)[np.full(len(i),c)]]); sc.append(det.score(F(D,n,np.full(len(n),c),L[n],A[n],P))); ii.append(n)
        sc=np.concatenate(sc); ii=np.concatenate(ii); Y.append(((D.y[ii]==1)&(sc>=thr(sc[D.y[ii]==0]))).astype(int))
    return xgb(dict(ntree=200,depth=4,lr=.05,mcw=5,bag=1),np.vstack(X),np.concatenate(Y))
def run(D,sc,idx,na,nc,P):
    C=np.zeros(len(D.X),int); L=np.full(D.X.shape,np.nan); A=L.copy()
    for t,i in D.steps(idx):
        if t: j=i-1; m=MASK[C[j]]; L[i]=np.where(m,D.X[j],L[j]); A[i]=np.where(m,0,A[j]+1)
        i=i[~np.isnan(D.nreq[i])]
        if not len(i): continue
        st=F(D,i,C[i],L[i],A[i],P); ch=np.stack([sc.score(np.c_[st,np.eye(3)[np.full(len(i),c)]]) for c in range(3)],1).argmax(1)
        m=MASK[C[i]]; age=np.where(m,0,np.where(np.isnan(A[i]),t,A[i])+1); ch=np.where(age[:,0]>=na,0,ch); ch=np.where(age[:,4]>=nc,2,ch); C[i+1]=ch
    return C
def ev(D,det,C,idx,P):
    L,A=D.hist(idx,C); q=idx[D.pos[idx]>0]; return q,C[q],det.score(F(D,q,C[q],L[q],A[q],P))
def summ(D,parts):
    r=np.vstack([np.c_[D.y[q],D.det[q],s>=th,COST[c]] for q,c,s,th in parts]); m=r[:,1]==1
    return dict(rec=r[m,2].mean(),allrec=r[r[:,0]==1,2].mean(),fpr=r[r[:,0]==0,2].mean(),acc=(r[:,0]==r[:,2]).mean(),sens=r[:,3].mean())
