"""Two-step sensing WITHOUT any history: in step 1 every column that needs an unmeasured sensor is blank.
raw = Type, Air, Process, Speed, Torque, Wear.  gap = Type, Speed, Torque, Wear, Gap.  five = Type, Speed, Gap, Power, Strain.  usage: no_history.py SEEDS SETS MODELS(|) SHARES OUT.pkl JOBS"""
import sys,os,pickle,multiprocessing as mp_
H=os.path.dirname(os.path.abspath(__file__)); q={'__name__':'m','__file__':H+'/small_matrix.py'}; exec(open(H+'/small_matrix.py').read(),q); g=q['g']; np=g['np']; R=q['q']; ET=g['ExtraTreesClassifier']
NAMES=dict(raw='TApSQW',gap='TSQWD',five='TSDPX')
def feat(names):
    f=q['feat'](names); no=np.array([n in 'ApWDX' for n in names])
    def h(r,full,l):
        X=f(r,True,l).astype(float)
        if not full: X[:,no]=np.nan
        return X
    return h
class Fill:                                   # blank -> -1, a value no sensor can have
    def __init__(s,m): s.m=m
    def fit(s,X,y): s.m.fit(np.nan_to_num(X,nan=-1),y); return s
    def predict_proba(s,X): return s.m.predict_proba(np.nan_to_num(X,nan=-1))
class Two:                                    # one model per step
    def __init__(s,mk): s.mk=mk
    def fit(s,X,y): b=np.isnan(X).any(1); s.a=s.mk().fit(X[b],y[b]); s.c=s.mk().fit(X[~b],y[~b]); return s
    def predict_proba(s,X):
        b=np.isnan(X).any(1); o=np.zeros((len(X),2))
        if b.any(): o[b]=s.a.predict_proba(X[b])
        if (~b).any(): o[~b]=s.c.predict_proba(X[~b])
        return o
et=lambda:Fill(ET(150,min_samples_leaf=2,max_features=None,n_jobs=1,random_state=1)); B=g['BASE']
B.update({'ET':et,'ET per step':lambda:Two(et),'RF':lambda:Fill(g['RandomForestClassifier'](150,min_samples_leaf=5,n_jobs=1,random_state=1)),'CatBoost 600':lambda:g['cb'](iterations=600,depth=6)})
g['MIX'].update({'Vote: ET + CatBoost + XGB':['ET','CatBoost 600','XGB 600 d6']})
def go(a):
    s,ns,sh,j=a; g['SUSPICIOUS_SHARE']=sh; g['make_features']=feat(NAMES[s]); return [(f'{s} | {o[0]} | follow {sh:g}',*o[1:]) for o in g['job'](*j,ns)]
if __name__=='__main__':
    J=[(s,k,a,b) for s in map(int,sys.argv[1].split(',')) for k,(a,b) in enumerate(g['StratifiedGroupKFold'](5,shuffle=True,random_state=s).split(np.zeros(g['N']),g['any_failure'],g['machine']),1)]
    with mp_.get_context('fork').Pool(int(sys.argv[6])) as p: O=sum(p.map(go,[(f,sys.argv[3].split('|'),float(h),j) for f in sys.argv[2].split(',') for h in sys.argv[4].split(',') for j in J],chunksize=1),[])
    pickle.dump(O,open(sys.argv[5],'wb'))
