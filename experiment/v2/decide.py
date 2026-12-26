"Learned scheduler with smaller detector AND scheduler matrices; five new splits; usage: order jobs"
from simplify import *; import sys,pickle
B8=[c for c in BASEC if c not in('temp_age','torque')]; B9=[c for c in BASEC if c!='torque']; NP=[c for c in BASEC if c not in('dT','power','strain')]+['air','process']
CF={'big (det 16x10, sch 12x13)':(BASEC,4,4,4),'medium (det 7x10, sch 6x13)':(BASEC,2,1,2),'small (det 4x10, sch 3x13)':(BASEC,1,1,1),'small, 9 columns (no torque)':(B9,1,1,1),'small, 8 columns (no torque,temp_age)':(B8,1,1,1),'medium, NO physics':(NP,2,1,2)}
def sset(D,n,sd): return scheds(D,sd) if n==4 else [rs(D,sd),refresh(D,20,999)][:n]
def feat(D,i,c,L,A,N,full=False): d=cols(D,i,c,L,A,full); return np.column_stack([d[k] for k in N])
def det_(D,tr,cf,sd=1):
    N,ns,nf,_=cf; X,Y=[],[]
    for C in sset(D,ns,sd):
        L,A=D.hist(tr,C)
        for c in range(3): X.append(feat(D,tr,np.full(len(tr),c),L[tr],A[tr],N)); Y.append(D.y[tr])
    for _ in range(nf): X.append(feat(D,tr,np.zeros(len(tr),int),L[tr],A[tr],N,True)); Y.append(D.y[tr])
    X=np.vstack(X); return xgb(BASE,X,np.concatenate(Y)),X.shape
def sch_(D,tr,cf,sd=1):
    N,_,_,ns=cf; X,Y=[],[]
    for a,b in GroupKFold(3).split(tr,groups=D.g[tr]):
        a,b=tr[a],tr[b]; det=det_(D,a,cf,sd)[0]; sc=[];ii=[]
        for C in sset(D,ns,sd+7):
            L,A=D.hist(b,C); i=b[~np.isnan(D.nreq[b])]; n=i+1; st=feat(D,i,C[i],L[i],A[i],N)
            for c in range(3): X.append(np.c_[st,np.eye(3)[np.full(len(i),c)]]); sc.append(det.score(feat(D,n,np.full(len(n),c),L[n],A[n],N))); ii.append(n)
        sc=np.concatenate(sc); ii=np.concatenate(ii); Y.append(((D.y[ii]==1)&(sc>=thr(sc[D.y[ii]==0]))).astype(int))
    X=np.vstack(X); return xgb(dict(ntree=200,depth=4,lr=.05,mcw=5,bag=1),X,np.concatenate(Y)),X.shape
def run_(D,sc,idx,N,na=20):
    C=np.zeros(len(D.X),int); L=np.full(D.X.shape,np.nan); A=L.copy()
    for t,i in D.steps(idx):
        if t: j=i-1; m=MASK[C[j]]; L[i]=np.where(m,D.X[j],L[j]); A[i]=np.where(m,0,A[j]+1)
        i=i[~np.isnan(D.nreq[i])]
        if not len(i): continue
        st=feat(D,i,C[i],L[i],A[i],N); ch=np.stack([sc.score(np.c_[st,np.eye(3)[np.full(len(i),c)]]) for c in range(3)],1).argmax(1)
        age=np.where(MASK[C[i]],0,np.where(np.isnan(A[i]),t,A[i])+1); C[i+1]=np.where(age[:,0]>=na,0,ch)
    return C
def ev_(D,det,C,idx,N): L,A=D.hist(idx,C); q=idx[D.pos[idx]>0]; return q,C[q],det.score(feat(D,q,C[q],L[q],A[q],N))
FP=(.005,.01,.02); SD=(51,52,53,54,55)
def job(D,n,s,k,tv,te):
    cf=CF[n]; N=cf[0]; det,ds=det_(D,tv,cf); sc,ss=sch_(D,tv,cf); P={n:(run_(D,sc,tv,N),run_(D,sc,te,N))}
    if n.startswith('big'):
        x=rs(D,99); x[D.pos==0]=0; f=np.where(D.pos==0,0,2); R=refresh(D,20,999); P.update({'  same big detector: simple rule':(R,R),'  same big detector: random Control':(x,x),'  same big detector: always C':(f,f)})
    z={p:[] for p in P}
    for a,b in StratifiedGroupKFold(4,shuffle=True,random_state=3000+k).split(tv,D.y[tv],D.g[tv]):
        d=det_(D,tv[a],cf)[0]
        for p in P: q,c,sx=ev_(D,d,P[p][0],tv[b],N); z[p].append(sx[D.y[q]==0])
    return [(p,s,*ev_(D,det,P[p][1],te,N),{f:thr(np.concatenate(z[p]),f) for f in FP},ds,ss) for p in P]
if __name__=='__main__':
    od=sys.argv[1]; D=prep(Data(od)); import decide
    O=sum(Parallel(int(sys.argv[2]))(delayed(decide.job)(D,n,s,k,*x) for n in CF for s in SD for k,x in splits(D,s)),[]); pickle.dump(O,open(f'decide_{od}.pkl','wb'))
    P=list(dict.fromkeys(o[0] for o in O)); t=pd.DataFrame([dict(v=p,target=f,s=s,**summ(D,[(q,c,sx,t[f]) for a,b,q,c,sx,t,_,_ in O if a==p and b==s])) for p in P for f in FP for s in SD])
    b=t[t.v==P[0]].set_index(['target','s']).rec; t['d']=[r.rec-b[r.target,r.s] for r in t.itertuples()]; g=t.groupby(['target','v'],sort=False)
    o=pd.concat([g[['rec','allrec','fpr','acc']].mean()*100,g.sens.mean(),(g.d.agg(['mean','min','max'])*100)],axis=1).round(2); print('TEST',od); print(o.to_string())
    for p in P: a=[x for x in O if x[0]==p]; c=np.concatenate([x[3] for x in a]); print(p,'det',a[0][6],'sch',a[0][7],'Control mix A/B/C %',(np.bincount(c,minlength=3)/len(c)*100).round(1))
