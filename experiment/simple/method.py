"""Final method: history-aware look-ahead scheduler + mode-aware random-forest detector (self-contained; needs data.py)."""
from data import *
from xgboost import XGBRegressor
from joblib import Parallel,delayed
from sklearn.model_selection import GroupKFold
MODES=['Heat Dissipation Failure','Power Failure','Overstrain Failure','Tool Wear Failure']; EYE=np.eye(3); T=['L','M','H']
SETS={ # detector columns, columns of the four per-failure forests
 True :(['speed','wear',*T,'dT','power','strain'],[['dT','speed'],['power'],['strain',*T],['wear']]),
 False:(['speed','torque','wear',*T,'air','process'],[['air','process','speed'],['torque','speed'],['torque','wear',*T],['wear']])}
def prep(order):
    D=Data(order); inc=D.type@np.array([2,3,5.]); D.cum=pd.Series(inc).groupby(D.g).cumsum().values-inc; D.dg=D.d.Diagnostic.values; D.lastpos=pd.Series(D.pos).groupby(D.g).transform('max').values; return D
# ---------- what the models may see ----------
def build(D,i,c,st,sw):
    "columns of rows i under Control c (0=A,1=B,2=C,3=all sensors); st/sw = row where temperatures/wear were last read before i (-1 = never)"
    c=np.broadcast_to(c,len(i)); m=np.vstack([MASK,[True]*5])[c]; N=np.where(m,D.X[i],np.nan); k=lambda s,j:np.where(s>=0,D.X[np.maximum(s,0),j],np.nan)
    air=np.where(m[:,0],N[:,0],k(st,0)); pr=np.where(m[:,1],N[:,1],k(st,1)); est=D.cum[i]+np.where(sw>=0,D.X[np.maximum(sw,0),4]-D.cum[np.maximum(sw,0)],0); w=np.where(m[:,4],N[:,4],est); sp,tq=N[:,2],N[:,3]
    return dict(speed=sp,torque=tq,wear=w,air=air,process=pr,dT=pr-air,power=tq*sp*2*np.pi/60,strain=tq*w,**{t:D.type[i,j] for j,t in enumerate(T)})
def last_read(D,idx,C):
    "row of the last earlier temperature / wear reading, strictly before each row"
    N=len(D.X); a=np.full(N,-1); w=np.full(N,-1)
    for t,i in D.steps(idx):
        if t: a[i]=np.where(C[i-1]==0,i-1,a[i-1]); w[i]=np.where(C[i-1]==2,i-1,w[i-1])
    return a,w
M=lambda d,n:np.nan_to_num(np.column_stack([d[k] for k in n]),nan=-1); LG=lambda p:np.log(np.clip(p,1e-4,1-1e-4)/(1-np.clip(p,1e-4,1-1e-4))); P1=lambda m,X:m.predict_proba(X)[:,1]
# ---------- detector ----------
def det_matrix(D,tr,seed=1):
    "each training inspection seen four ways: under A, B, C (with a B-heavy history) and with all sensors"
    C=np.random.default_rng(seed).choice(3,len(D.X),p=(.07,.88,.05)); C[D.pos==0]=0; a,w=last_read(D,tr,C); V=[build(D,tr,c,a[tr],w[tr]) for c in range(4)]
    return {k:np.concatenate([v[k] for v in V]) for k in V[0]},np.tile(tr,4)
def fit_detector(D,tr,phys=True,nt=150):
    d,ix=det_matrix(D,tr); N,E=SETS[phys]; rf=lambda X,y,**k:RandomForestClassifier(n_jobs=1,random_state=1,**k).fit(X,y)
    a=rf(M(d,N),D.det[ix],n_estimators=nt,min_samples_leaf=2); ms=[rf(M(d,n),(D.dg[ix]==k).astype(int),n_estimators=nt//2,min_samples_leaf=5,max_features=None) for k,n in zip(MODES,E)]
    return lambda e:(LG(P1(a,M(e,N)))+LG(1-np.prod([1-P1(m,M(e,n)) for m,n in zip(ms,E)],0)))/2
# ---------- scheduler ----------
def state(D,t,st,sw,phys=True):
    k=sw>=0; j=np.maximum(sw,0); w=np.where(k,D.X[j,4]+D.cum[t]-D.cum[j],D.cum[t]); tmp=[D.X[st,1]-D.X[st,0]] if phys else [D.X[st,0],D.X[st,1]]
    return np.column_stack([*tmp,t-st,w,np.where(k,t-sw,np.nan),D.type[t]])
def sch_matrix(D,tr,phys=True,H=10,reps=4,seed=0):
    "state of a training machine -> how many more failures are caught in the next H inspections if the next Control is A (or C) instead of B"
    r=np.random.default_rng(seed); XX,TA,TC=[],[],[]; sg=lambda x:1/(1+np.exp(-x/.5))
    for a,b in GroupKFold(3).split(tr,groups=D.g[tr]):
        a,b=tr[a],tr[b]; f=fit_detector(D,a,phys,60); q=b[D.pos[b]>0]; j=np.minimum(r.integers(1,21,len(q)),D.pos[q]); th=thr(f(build(D,q,1,q-j,np.full(len(q),-1)))[D.y[q]==0]); fail=b[D.det[b]==1]
        for _ in range(reps):
            t=b[D.pos[b]<D.lastpos[b]]; st=t-np.minimum(r.integers(0,41,len(t)),D.pos[t]); kw=r.integers(0,61,len(t)); sw=np.where((kw<=D.pos[t])&(r.random(len(t))<.6),t-kw,-1); ix=np.full(len(D.X),-1); ix[t]=np.arange(len(t))
            J=np.array([(ix[x-h],x,h) for x in fail for h in range(1,min(H,D.pos[x])+1)]); I,x,h=J.T; one=h==1; p=lambda i,s,w,c:sg(f(build(D,i,c,s,w))-th); old=p(x,st[I],sw[I],1); nx=t[I]+1; gA=np.empty(len(x)); gC=np.empty(len(x))
            gA[one]=p(x[one],st[I][one],sw[I][one],0); gA[~one]=p(x[~one],nx[~one],sw[I][~one],1); gC[one]=p(x[one],st[I][one],sw[I][one],2); gC[~one]=p(x[~one],st[I][~one],nx[~one],1)
            dA=np.zeros(len(t)); dC=np.zeros(len(t)); np.add.at(dA,I,gA-old); np.add.at(dC,I,gC-old); XX.append(state(D,t,st,sw,phys)); TA.append(dA); TC.append(dC)
    return np.vstack(XX),np.concatenate(TA),np.concatenate(TC)
def fit_scheduler(D,tr,phys=True):
    X,gA,gC=sch_matrix(D,tr,phys); R=lambda y:XGBRegressor(n_estimators=150,max_depth=3,learning_rate=.05,min_child_weight=60,subsample=.7,n_jobs=1,random_state=1).fit(X,y); return R(gA),R(gC)
def run_scheduler(D,idx,m,phys=True):
    "closed loop: first inspection uses A; then the Control with the largest predicted gain (B = 0) is used next"
    N=len(D.X); C=np.ones(N,int); C[D.pos==0]=0; st=np.arange(N); sw=np.full(N,-1)
    for t,i in D.steps(idx):
        if t: st[i]=np.where(C[i]==0,i,st[i-1]); sw[i]=np.where(C[i]==2,i,sw[i-1])
        n=i[D.pos[i]<D.lastpos[i]]
        if len(n): X=state(D,n,st[n],sw[n],phys); C[n+1]=np.c_[m[0].predict(X),np.zeros(len(n)),m[1].predict(X)].argmax(1)
    return C
# ---------- baselines and scoring ----------
def fixed(D,k,o): u=(np.random.default_rng(900+o).random(D.g.max()+1)[D.g]*k).astype(int); C=np.ones(len(D.X),int); C[D.pos%k==u]=0; C[D.pos==0]=0; return C
def rand(D,o): C=np.random.default_rng(800+o).integers(0,3,len(D.X)); C[D.pos==0]=0; return C
def const(D,c): C=np.full(len(D.X),c); C[D.pos==0]=0; return C
def score(D,f,C,idx,full=False): a,w=last_read(D,idx,C); q=idx[D.pos[idx]>0]; return q,f(build(D,q,3 if full else C[q],a[q],w[q]))
