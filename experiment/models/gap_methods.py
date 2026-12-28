"""Other METHODS for the version without products (Type, Speed, Torque, Wear, Gap), with history and two-step sensing.
usage: gap_methods.py SEEDS MODELS(| or all) SHARES AUG(comma: number of old-temperature views per inspection) OUT.pkl JOBS"""
import sys,os,pickle,multiprocessing as mp_
H=os.path.dirname(os.path.abspath(__file__)); q={'__name__':'m','__file__':H+'/small_matrix.py'}; exec(open(H+'/small_matrix.py').read(),q); g=q['g']; np=g['np']; f=q['feat']('TSQWD'); N=g['N']; pos=g['position']; ET=g['ExtraTreesClassifier']
CAUSE=np.zeros(N,int)
for i,c in enumerate(g['KNOWN'],1): CAUSE[g['data']['Diagnostic'].values==c]=i
def last_view(seed):
    m=(np.random.default_rng(seed).random(N)<.15)|(pos==0); w=np.maximum.accumulate(np.where(m,np.arange(N),-1)); l=np.full(N,-1); l[1:]=w[:-1]; l[pos==0]=-1; return l
VIEWS=[last_view(s) for s in range(1,6)]; AUG=1
def XY(r):
    X=[f(r,False,VIEWS[k][r]) for k in range(AUG)]+[f(r,True,VIEWS[0][r])]*AUG; return np.vstack(X),np.tile(CAUSE[r],2*AUG)
p1=lambda m,X:m.predict_proba(X)[:,1]; two=lambda p:np.column_stack([1-p,p])
class Bin:
    def __init__(s,mk): s.mk=mk
    def fit(s,X,y): s.m=s.mk().fit(X,(y>0).astype(int)); return s
    def predict_proba(s,X): return two(p1(s.m,X))
class Cause:                                  # one model for each failure cause; risk = at least one cause
    def __init__(s,mk): s.mk=mk
    def fit(s,X,y): s.m=[s.mk().fit(X,(y==c).astype(int)) for c in (1,2,3,4)]; return s
    def predict_proba(s,X): return two(1-np.prod([1-p1(m,X) for m in s.m],0))
class Multi:                                  # one model with five classes
    def __init__(s,mk): s.mk=mk
    def fit(s,X,y): s.m=s.mk().fit(X,y); return s
    def predict_proba(s,X): return two(1-s.m.predict_proba(X)[:,0])
class Step:                                   # one model per step; the step is known from the 5-sensor marker
    def __init__(s,mk): s.mk=mk
    def fit(s,X,y): h=len(X)//2; s.a=s.mk().fit(X[:h],y[:h]); s.b=s.mk().fit(X[h:],y[h:]); s.k=0; return s
    def predict_proba(s,X): return (s.b if STEP2[0] else s.a).predict_proba(X)
class Mixed:                                  # trees also see random weighted sums of the (log) columns, learned without naming any formula
    def __init__(s,mk,k=30): s.mk=mk; s.k=k
    def t(s,X):
        Z=np.where(np.isnan(X),s.med,X); L=np.column_stack([Z[:,0],np.log(Z[:,1]),np.log(Z[:,2]+1),np.log(Z[:,3]+1),Z[:,4]]); 
        if not hasattr(s,'mu'): s.mu,s.sd=L.mean(0),L.std(0); s.R=np.random.default_rng(1).normal(size=(5,s.k))
        L=(L-s.mu)/s.sd; return np.column_stack([Z,L@s.R])
    def fit(s,X,y): s.med=np.nanmedian(X,0); s.m=s.mk().fit(s.t(X),y); return s
    def predict_proba(s,X): return s.m.predict_proba(s.t(X))
STEP2=[False]
def f2(r,full,l): STEP2[0]=bool(full); return f(r,full,l)
et=lambda **k:(lambda:g['rf'](ET,**{'max_features':None,**k})); cat=lambda:g['cb'](iterations=300,depth=6); mlp=lambda:g['sc'](g['MLPClassifier']((64,64),alpha=1e-2,max_iter=60,learning_rate_init=.003,random_state=1))
B=g['BASE']; B.clear(); B.update({'ET (now)':lambda:Bin(et()),'ET 500 trees':lambda:Bin(et(n_estimators=500)),'ET, one model per step':lambda:Step(lambda:Bin(et())),'ET, one model per cause':lambda:Cause(et()),'ET, five classes':lambda:Multi(et()),
'XGB, one model per cause':lambda:Cause(lambda:g['xg'](n_estimators=300)),'CatBoost, one model per cause':lambda:Cause(cat),'MLP, one model per cause':lambda:Cause(mlp),'MLP':lambda:Bin(mlp),'ET, random mixtures':lambda:Bin(lambda:Mixed(et())),'ET, random mixtures per cause':lambda:Cause(lambda:Mixed(et()))})
M=g['MIX']; M.clear(); M.update({'2 models: ET cause + CatBoost cause':['ET, one model per cause','CatBoost, one model per cause'],'2 models: ET + MLP':['ET (now)','MLP'],'3 models: ET cause + CatBoost cause + MLP cause':['ET, one model per cause','CatBoost, one model per cause','MLP, one model per cause'],'2 models: ET cause + mixtures cause':['ET, one model per cause','ET, random mixtures per cause']})
g['make_features']=f2; g['XY']=XY
def go(a):
    global AUG
    ns,sh,AUG,j=a; g['SUSPICIOUS_SHARE']=sh; return [(f'{o[0]} | follow {sh:g} | views {AUG}',*o[1:]) for o in g['job'](*j,ns)]
if __name__=='__main__':
    ns=[*B,*M] if sys.argv[2]=='all' else sys.argv[2].split('|')
    J=[(s,k,a,b) for s in map(int,sys.argv[1].split(',')) for k,(a,b) in enumerate(g['StratifiedGroupKFold'](5,shuffle=True,random_state=s).split(np.zeros(N),g['any_failure'],g['machine']),1)]
    with mp_.get_context('fork').Pool(int(sys.argv[6])) as p: O=sum(p.map(go,[(ns,float(h),int(v),j) for h in sys.argv[3].split(',') for v in sys.argv[4].split(',') for j in J],chunksize=1),[])
    pickle.dump(O,open(sys.argv[5],'wb'))
