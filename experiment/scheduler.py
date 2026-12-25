from features_models import *; from sklearn.model_selection import GroupKFold

def scheds(D,sd): return [rsched(D,sd),rsched(D,sd+50),refresh(D,8,8),refresh(D,20,20)]
def fitdet(D,tr,kind,phys=True,sd=1):
    X,Y=[],[]
    for C in scheds(D,sd):
        L,A=D.hist(tr,C)
        for c in range(3): X.append(F(D,tr,np.full(len(tr),c),L[tr],A[tr],phys)); Y.append(D.y[tr])
    return mk(kind).fit(np.vstack(X),np.concatenate(Y))
def state(D,i,c,L,A,phys=True):   # information available AFTER inspecting row i with Control c
    return F(D,i,c,L,A,phys)
def fitsch(D,tr,kind,phys=True,sd=1,cost=0.):
    """detector-aware: learn P(next row is a failure AND would be caught | state now, candidate Control)"""
    X,Y=[],[]
    for a,b in GroupKFold(3).split(tr,groups=D.g[tr]):
        a,b=tr[a],tr[b]; det=fitdet(D,a,kind,phys,sd)
        sc=[];ii=[]
        for C in scheds(D,sd+7):
            L,A=D.hist(b,C); i=b[~np.isnan(D.nreq[b])]; n=i+1
            for c in range(3):
                s=det.predict_proba(F(D,n,np.full(len(n),c),L[n],A[n],phys))[:,1]
                X.append(np.c_[state(D,i,C[i],L[i],A[i],phys),np.eye(3)[np.full(len(i),c)]]); sc.append(s); ii.append(n)
        sc=np.concatenate(sc); ii=np.concatenate(ii); Y.append(((D.y[ii]==1)&(sc>=thr(sc[D.y[ii]==0]))).astype(int))
    return XGBClassifier(n_estimators=200,max_depth=4,learning_rate=.05,subsample=.8,colsample_bytree=.8,min_child_weight=5,n_jobs=1,random_state=sd,eval_metric='logloss').fit(np.vstack(X),np.concatenate(Y))
def run(D,sch,idx,na,nc,phys=True):
    C=np.zeros(len(D.X),int); L=np.full(D.X.shape,np.nan); A=L.copy()
    for t,i in D.steps(idx):
        if t: j=i-1; m=MASK[C[j]]; L[i]=np.where(m,D.X[j],L[j]); A[i]=np.where(m,0,A[j]+1)
        i=i[~np.isnan(D.nreq[i])]
        if not len(i): continue
        st=state(D,i,C[i],L[i],A[i],phys); P=np.stack([sch.predict_proba(np.c_[st,np.eye(3)[np.full(len(i),c)]])[:,1] for c in range(3)],1)
        ch=P.argmax(1); m=MASK[C[i]]; age=np.where(m,0,np.where(np.isnan(A[i]),98,A[i])+1)
        ch=np.where(age[:,0]>=na,0,ch); ch=np.where(age[:,4]>=nc,2,ch); C[i+1]=ch
    return C
