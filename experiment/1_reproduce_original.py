from data_utils import *; import sys
order=sys.argv[1]; D=Data(order); out=[]
for k,tr,va,te in D.folds():
    if order=='date': print(k,[len(x) for x in (tr,va,te)],[D.y[x].sum() for x in (tr,va,te)])
    med=np.median(D.X[tr],0)
    det=RandomForestClassifier(300,min_samples_leaf=2,max_features='sqrt',class_weight='balanced_subsample',random_state=2026,n_jobs=-1)
    det.fit(np.vstack([cur(D,tr,np.full(len(tr),c),med) for c in range(3)]),np.tile(D.y[tr],3))
    XS,YS=[],[]
    for sd in range(7000,7005):
        C=np.random.default_rng(sd).integers(0,3,len(D.X)); L,A=D.hist(tr,C); i=tr[~np.isnan(D.nreq[tr])]
        XS.append(np.hstack([cur(D,i,C[i],med),hfeat(L[i],A[i],med)])); YS.append(D.nreq[i])
    sch=RandomForestClassifier(200,min_samples_leaf=3,max_features='sqrt',class_weight='balanced_subsample',random_state=7070,n_jobs=-1).fit(np.vstack(XS),np.concatenate(YS))
    sch.n_jobs=1; r={}
    for nm,idx in (('va',va),('te',te)):
        C=np.zeros(len(D.X),int); L=np.full(D.X.shape,np.nan); A=L.copy()
        for t,i in D.steps(idx):
            if t: j=i-1; m=MASK[C[j]]; L[i]=np.where(m,D.X[j],L[j]); A[i]=np.where(m,0,A[j]+1)
            P=sch.predict_proba(np.hstack([cur(D,i,C[i],med),hfeat(L[i],A[i],med)]))[:,:3]
            n=i+1; ok=(n<len(D.X)); ok[ok]&=D.g[n[ok]]==D.g[i[ok]]; C[n[ok]]=P[ok].argmax(1)
        q=idx[D.pos[idx]>0]; r[nm]=(q,C[q],det.predict_proba(cur(D,q,C[q],med))[:,1])
    q,c,s=r['va']; th=thr(s[D.y[q]==0]); q,c,s=r['te']
    out.append(pd.DataFrame(dict(f=k,i=q,c=c,s=s,a=s>=th,y=D.y[q],req=D.req[q],diag=D.d.Diagnostic.values[q])))
o=pd.concat(out); o.to_pickle(f'repro_{order}.pkl'); dt=o[o.req<3]
print(order,'n',len(o),'coverage',(dt.c==dt.req).mean(),'recall det',dt.a.mean(),'fold-mean',dt.groupby('f').a.mean().mean(),'all-fail recall',o[o.y==1].a.mean(),'FPR',o[o.y==0].a.mean(),'acc',(o.a==o.y).mean(),'AP',average_precision_score(o.y,o.s),'sensors',COST[o.c].mean(),'mix',o.c.value_counts(normalize=True).to_dict())
print(dt.groupby('diag').agg(n=('a','size'),rec=('a','mean')).T)
