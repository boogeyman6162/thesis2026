"The original thesis pipeline (Steps 1-12: RF detector without history, RF scheduler for required Control) on the same outer splits. usage: order"
from data import *; import sys,pickle; from joblib import Parallel,delayed
def one(D,s,k,tr,va,te):
    med=np.median(D.X[tr],0); rf=dict(max_features='sqrt',class_weight='balanced_subsample',n_jobs=1)
    det=RandomForestClassifier(300,min_samples_leaf=2,random_state=2026,**rf).fit(np.vstack([cur(D,tr,np.full(len(tr),c),med) for c in range(3)]),np.tile(D.y[tr],3)); XS,YS=[],[]
    for sd in range(7000,7005): C=np.random.default_rng(sd).integers(0,3,len(D.X)); L,A=D.hist(tr,C); i=tr[~np.isnan(D.nreq[tr])]; XS.append(np.hstack([cur(D,i,C[i],med),hfeat(L[i],A[i],med)])); YS.append(D.nreq[i])
    sch=RandomForestClassifier(200,min_samples_leaf=3,random_state=7070,**rf).fit(np.vstack(XS),np.concatenate(YS)); r=[]
    for idx in(va,te):
        C=np.zeros(len(D.X),int); L=np.full(D.X.shape,np.nan); A=L.copy()
        for t,i in D.steps(idx):
            if t: j=i-1; m=MASK[C[j]]; L[i]=np.where(m,D.X[j],L[j]); A[i]=np.where(m,0,A[j]+1)
            i=i[~np.isnan(D.nreq[i])]
            if len(i): C[i+1]=sch.predict_proba(np.hstack([cur(D,i,C[i],med),hfeat(L[i],A[i],med)]))[:,:3].argmax(1)
        q=idx[D.pos[idx]>0]; r.append((q,C[q],det.predict_proba(cur(D,q,C[q],med))[:,1]))
    (qv,_,sv),(q,c,x)=r; return 'original thesis method',s,0,k,q,x,c,{f:thr(sv[D.y[qv]==0],f) for f in(.0025,.005,.01,.02)}
if __name__=='__main__':
    D=Data(sys.argv[1]); J=[(s,k,tr,va,te) for s in(71,72,73,74,75) for k,tr,va,te in D.folds(s,3000)]
    pickle.dump(Parallel(4)(delayed(one)(D,*j) for j in J),open(f'orig_{sys.argv[1]}.pkl','wb'))
