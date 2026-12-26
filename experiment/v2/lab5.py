"Round 5: look-ahead scheduler over all three Controls, and horizon. usage: part nparts"
from lab4 import *
from xgboost import XGBRegressor
sg=lambda x:1/(1+np.exp(-x/.5))
def vw(D,i,st,sw,c):
    "columns at rows i under Control c; temperatures last read at row st, wear last read at row sw (-1 = never)"
    n=len(i); L=np.full((n,5),np.nan); A=np.full((n,5),np.nan); L[:,0]=D.X[st,0]; L[:,1]=D.X[st,1]; k=sw>=0; L[k,4]=D.X[sw[k],4]; A[k,4]=i[k]-1-sw[k]; return cols(D,i,np.full(n,c),L,A)
def state(D,t,st,sw):
    w=np.where(sw>=0,D.X[np.maximum(sw,0),4]+D.cum[t]-D.cum[np.maximum(sw,0)],D.cum[t]); return np.c_[D.X[st,1]-D.X[st,0],t-st,w,np.where(sw>=0,t-sw,np.nan),D.type[t]]
def lookfit3(D,tr,oof,H=20,reps=4,seed=0):
    r=np.random.default_rng(seed); XX,TA,TC=[],[],[]; last=pd.Series(D.pos).groupby(D.g).transform('max').values
    for b,f,th in oof:
        fail=b[D.det[b]==1]
        for rep in range(reps):
            t=b[D.pos[b]<last[b]]; st=t-np.minimum(r.integers(0,41,len(t)),D.pos[t]); kw=r.integers(0,61,len(t)); sw=np.where((kw<=D.pos[t])&(r.random(len(t))<.6),t-kw,-1); ix=np.full(len(D.X),-1); ix[t]=np.arange(len(t)); I,J,Q=[],[],[]
            for x in fail:
                for h in range(1,min(H,D.pos[x])+1): I.append(ix[x-h]); J.append(x); Q.append(h)
            I,J,Q=map(np.array,(I,J,Q)); one=Q==1; p=lambda j,a,w,c:sg(f(vw(D,j,a,w,c))-th); old=p(J,st[I],sw[I],1); nx=t[I]+1
            nA=np.empty(len(J)); nC=np.empty(len(J)); nA[one]=p(J[one],st[I][one],sw[I][one],0); nC[one]=p(J[one],st[I][one],sw[I][one],2); nA[~one]=p(J[~one],nx[~one],sw[I][~one],1); nC[~one]=p(J[~one],st[I][~one],nx[~one],1)
            dA=np.zeros(len(t)); dC=np.zeros(len(t)); np.add.at(dA,I,nA-old); np.add.at(dC,I,nC-old); XX.append(state(D,t,st,sw)); TA.append(dA); TC.append(dC)
    X=np.vstack(XX); R=lambda y:XGBRegressor(n_estimators=150,max_depth=3,learning_rate=.05,min_child_weight=60,subsample=.7,n_jobs=1,random_state=1).fit(X,y)
    return R(np.concatenate(TA)),R(np.concatenate(TC))
def look3(D,idx,m,useC=True):
    N=len(D.X); C=np.ones(N,int); C[D.pos==0]=0; st=np.arange(N); sw=np.full(N,-1)
    for t,i in D.steps(idx):
        if t: st[i]=np.where(C[i]==0,i,st[i-1]); sw[i]=np.where(C[i]==2,i,sw[i-1])
        n=i[~np.isnan(D.nreq[i])]
        if len(n): X=state(D,n,st[n],sw[n]); q=np.c_[m[0].predict(X),np.zeros(len(n)),m[1].predict(X) if useC else np.full(len(n),-9.)]; C[n+1]=q.argmax(1)
    return C
if __name__=='__main__':
    p,n=int(sys.argv[1]),int(sys.argv[2]); D=prep(Data('date')); J=[(s,k,tr,te) for s in(61,62,63) for k,(tr,te) in splits(D,s)][p::n]; O=[]
    for s,k,tr,te in J:
        f=blend(D,tr,[bh(D,1)]); oo=oofs(D,tr)
        for o in(0,1,2): C=every(D,te,20,offs(D,o)); a,x=sc_(D,f,C,te); O.append(('fixed: A every 21',s,o,a,x,C[a]))
        for H in(5,10,20,40):
            m=lookfit3(D,tr,oo,H)
            for uc in(0,1): C=look3(D,te,m,uc); a,x=sc_(D,f,C,te); O.append((f'look-ahead H{H} '+('A/B/C' if uc else 'A/B'),s,0,a,x,C[a]))
    pickle.dump(O,open(f'lab4_L5_{p}.pkl','wb'))
