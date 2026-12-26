"Round 4: history-gated and look-ahead schedulers; every policy averaged over random start offsets. usage: part nparts order seeds"
from lab3 import *
def offs(D,o): return np.random.default_rng(900+o).random(D.g.max()+1)
def every(D,idx,k,u):
    "fixed rule: A every k+1 inspections with a random phase per machine"
    o=(u[D.g]*(k+1)).astype(int); C=np.ones(len(D.X),int); C[(D.pos%(k+1))==o]=0; C[D.pos==0]=0; return C
def gate(D,idx,a,b,tau,u):
    "A when temperatures are older than a (last difference <= tau) or b (otherwise); the first limit is shortened at random"
    C=np.ones(len(D.X),int); C[D.pos==0]=0; dt=D.X[:,1]-D.X[:,0]; last=np.zeros(len(D.X)); age=np.zeros(len(D.X)); fr=np.ones(D.g.max()+1)*u
    for t,i in D.steps(idx):
        if t==0: last[i]=dt[i]
        else:
            A_=C[i]==0; last[i]=np.where(A_,dt[i],last[i-1]); age[i]=np.where(A_,0,age[i-1]+1); fr[D.g[i[A_]]]=0
        n=i[~np.isnan(D.nreq[i])]; lim=np.where(last[n]<=tau,a,b); C[n+1]=np.where(age[n]+1>=np.maximum(1,np.ceil(lim*(1-fr[D.g[n]]))),0,1)
    return C
def look(D,idx,m,u,cap=60):
    "look-ahead scheduler: A when the model predicts more failures caught over the next inspections"
    C=np.ones(len(D.X),int); C[D.pos==0]=0; dt=D.X[:,1]-D.X[:,0]; last=np.zeros(len(D.X)); age=np.zeros(len(D.X))
    for t,i in D.steps(idx):
        if t==0: last[i]=dt[i]
        else: A_=C[i]==0; last[i]=np.where(A_,dt[i],last[i-1]); age[i]=np.where(A_,0,age[i-1]+1)
        n=i[~np.isnan(D.nreq[i])]
        if len(n): C[n+1]=np.where((m.predict(np.c_[last[n],age[n],D.cum[n],D.type[n]])>0)|(age[n]>=cap),0,1)
    return C
def bview(D,i,src,c):
    "columns when Control c is used at i and temperatures were last read at row src"
    n=len(i); L=np.full((n,5),np.nan); A=np.full((n,5),np.nan); L[:,0]=D.X[src,0]; L[:,1]=D.X[src,1]; return cols(D,i,np.full(n,c),L,A)
def lookfit(D,tr,oof,H=20,seed=0):
    r=np.random.default_rng(seed); XX,T=[],[]; sg=lambda x:1/(1+np.exp(-x/.5)); last=pd.Series(D.pos).groupby(D.g).transform('max').values
    for b,f,th in oof:
        fail=b[(D.det[b]==1)]; pa=dict(zip(fail,sg(f(bview(D,fail,fail,0))-th)))
        for rep in range(4):
            t=b[(D.pos[b]<last[b])]; k=np.minimum(r.integers(0,41,len(t)),D.pos[t]); s=t-k; dl=np.zeros(len(t)); w=dict(zip(t,range(len(t)))); I,J,F_=[],[],[]
            for x in fail:
                for h in range(1,H+1):
                    if x-h in w and D.g[x-h]==D.g[x]: I.append(w[x-h]); J.append(x); F_.append(h)
            I,J,F_=map(np.array,(I,J,F_)); old=sg(f(bview(D,J,s[I],1))-th); new=np.where(F_==1,[pa[j] for j in J],sg(f(bview(D,J,t[I]+1,1))-th)); np.add.at(dl,I,new-old)
            XX.append(np.c_[(D.X[s,1]-D.X[s,0]),k,D.cum[t],D.type[t]]); T.append(dl)
    from xgboost import XGBRegressor
    return XGBRegressor(n_estimators=150,max_depth=3,learning_rate=.05,min_child_weight=60,subsample=.7,n_jobs=1,random_state=1).fit(np.vstack(XX),np.concatenate(T))
GRID=[(a,b,t) for a in(4,8,14) for b in(25,45,90) for t in(8.8,9.2,9.7)]
def gsearch(D,tr,oof):
    best=None; idx=np.concatenate([b for b,_,_ in oof]); y=D.y; val=[]
    for a,b_,t in GRID:
        v=0
        for o in(50,51):
            C=gate(D,idx,a,b_,t,offs(D,o)); q,x=[],[]
            for b,f,th in oof: a1,x1=sc_(D,f,C,b); q.append(a1); x.append(x1-th)
            q,x=np.concatenate(q),np.concatenate(x); ps=x[D.det[q]==1]; ng=x[D.y[q]==0]; v+=np.mean([(ps>=thr(ng,z)).mean() for z in(.003,.005,.0075,.01,.015,.02)])
        val.append(v)
    return GRID[int(np.argmax(val))]
def oofs(D,tr,nt=60):
    o=[]
    for a,b in GroupKFold(3).split(tr,groups=D.g[tr]):
        a,b=tr[a],tr[b]; f=blend(D,a,[bh(D,1)],nt); q,x=sc_(D,f,every(D,b,20,offs(D,70)),b); o.append((b,f,thr(x[D.y[q]==0])))
    return o
if __name__=='__main__':
    p,n,od=int(sys.argv[1]),int(sys.argv[2]),sys.argv[3]; D=prep(Data(od)); SD=eval(sys.argv[4]); J=[(s,k,tr,te) for s in SD for k,(tr,te) in splits(D,s)][p::n]; O=[]
    for s,k,tr,te in J:
        f=blend(D,tr,[bh(D,1)]); oo=oofs(D,tr); g=gsearch(D,tr,oo); m=lookfit(D,tr,oo); X,y,sx=schdata(D,tr,lambda a:blend(D,a,[bh(D,1)],60),[bh(D,8)]); m1=sfit(X,y,sx,1); print(s,k,g,flush=True)
        for o in range(5):
            u=offs(D,o); P={'fixed: A every 21':every(D,te,20,u),'history-gated':gate(D,te,*g,u),'look-ahead':look(D,te,m,u)}
            for q,C in P.items(): a,x=sc_(D,f,C,te); O.append((q,s,o,a,x,C[a]))
        C=simu(D,m1,te,999,.15); a,x=sc_(D,f,C,te); O.append(('one-step learned',s,0,a,x,C[a])); a,x=sc_(D,f,C,te,True); O.append(('ALL sensors',s,0,a,x,C[a]))
    pickle.dump(O,open(f'lab4_{od}_{p}.pkl','wb'))
