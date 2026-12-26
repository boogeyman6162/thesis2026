"Round 3 (splits 61-63, Date): schedulers for the new detector; training states like deployment; phase luck of the 20-inspection rule. usage: part nparts"
from lab2 import *
def bh(D,sd,p=(.07,.88,.05)): C=np.random.default_rng(sd).choice(3,len(D.X),p=p); C[D.pos==0]=0; return C
def viewsC(D,tr,Cs):
    ds=[]
    for C in Cs:
        L,A=D.hist(tr,C); ds+=[cols(D,tr,np.full(len(tr),c),L[tr],A[tr]) for c in range(3)]
    ds.append(cols(D,tr,np.zeros(len(tr),int),L[tr],A[tr],True)); return {k:np.concatenate([d[k] for d in ds]) for k in ds[0]},np.tile(tr,len(ds))
def blend(D,tr,Cs,nt=150):
    d,ix=viewsC(D,tr,Cs); yd=D.det[ix]; dg=D.d.Diagnostic.values[ix]; a=rf(M_(d,NM),yd,n_estimators=nt); ms=[rf(M_(d,n),(dg==k).astype(int),max_features=None,min_samples_leaf=5,n_estimators=nt//2) for k,n in zip(MODES,EXP)]
    return lambda e:(lg(P1(a,fill(M_(e,NM))))+lg(1-np.prod([1-P1(m,fill(M_(e,n))) for m,n in zip(ms,EXP)],0)))/2
SN=NM+['temp_age']; EYE=np.eye(3)
def schdata(D,tr,mk,Cs):
    X,Y,Sx=[],[],[]
    for a,b in GroupKFold(3).split(tr,groups=D.g[tr]):
        a,b=tr[a],tr[b]; f=mk(a); s_,n_=[],[]
        for C in Cs:
            L,A=D.hist(b,C); i=b[~np.isnan(D.nreq[b])]; n=i+1; st=M_(cols(D,i,C[i],L[i],A[i]),SN)
            for c in range(3): X.append(np.c_[st,EYE[np.full(len(i),c)]]); s_.append(f(cols(D,n,np.full(len(n),c),L[n],A[n]))); n_.append(n)
        s_,n_=np.concatenate(s_),np.concatenate(n_); th=thr(s_[D.y[n_]==0]); Y.append(D.det[n_]); Sx.append(s_-th)
    return np.vstack(X),np.concatenate(Y),np.concatenate(Sx)
def sfit(X,y,sx,soft):
    p=1/(1+np.exp(-sx/.5)) if soft else (sx>=0).astype(float); t=y*p; k=t>0
    XX=np.vstack([X,X[k]]); yy=np.r_[np.zeros(len(X)),np.ones(k.sum())]; w=np.r_[1-t,t[k]]
    return XGBClassifier(n_estimators=250,max_depth=4,learning_rate=.05,min_child_weight=3,subsample=.8,colsample_bytree=.8,n_jobs=1,random_state=1,eval_metric='logloss').fit(XX,yy,sample_weight=w)
def simu(D,m,idx,na=999,mar=0.):
    C=np.zeros(len(D.X),int); L=np.full(D.X.shape,np.nan); A=L.copy()
    for t,i in D.steps(idx):
        if t: j=i-1; k=MASK[C[j]]; L[i]=np.where(k,D.X[j],L[j]); A[i]=np.where(k,0,A[j]+1)
        i=i[~np.isnan(D.nreq[i])]
        if not len(i): continue
        st=M_(cols(D,i,C[i],L[i],A[i]),SN); q=np.stack([P1(m,np.c_[st,EYE[np.full(len(i),c)]]) for c in range(3)],1); q[:,1]*=1+mar; ch=q.argmax(1)
        age=np.where(MASK[C[i]],0,np.where(np.isnan(A[i]),t,A[i])+1); C[i+1]=np.where(age[:,0]>=na,0,ch)
    return C
def phase(D,k,o):
    C=np.ones(len(D.X),int); C[(D.pos%k)==o]=0; C[D.pos==0]=0; return C
if __name__=='__main__':
    p,n=map(int,sys.argv[1:]); D=prep(Data('date')); J=[(s,k,tr,te) for s in(61,62,63) for k,(tr,te) in splits(D,s)][p::n]; O=[]
    for s,k,tr,te in J:
        for nm,Cs in {'random views':[rs(D,1)],'B-heavy views':[bh(D,1)]}.items():
            f=blend(D,tr,Cs); pol={'rule 20':refresh(D,20,999)}
            if nm[0]=='B':
                pol.update({f'A every 21, phase {o}':phase(D,21,o) for o in(3,7,11,15,19)}); pol['ALL']=None
                X,y,sx=schdata(D,tr,lambda a:blend(D,a,Cs,60),[bh(D,8),bh(D,9,(.15,.7,.15))])
                for sf in(0,1):
                    m=sfit(X,y,sx,sf)
                    for na in(20,999):
                        for mar in((0,.15) if sf else (0,)): pol[f'learned soft{sf} cap{na} m{mar}']=simu(D,m,te,na,mar)
            for q,C in pol.items(): CC=refresh(D,20,999) if C is None else C; a,x=sc_(D,f,CC,te,C is None); O.append((nm+' | '+q,s,a,x,CC[a]))
    pickle.dump(O,open(f'lab3_{p}.pkl','wb'))
