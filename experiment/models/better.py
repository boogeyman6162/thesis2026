"""Trying to raise recall, accuracy and precision with the same two-step rule. Label for training and scoring: AI4I 2020 Machine failure.
simple = Type, Speed, Torque, Wear, Gap.  five = Type, Speed, Gap, Power, Strain.  five+wear = five and Wear.
'pairs' = the model itself multiplies every pair of its inputs.  'mono' = risk may only go up when wear (or torque x wear) goes up and when the gap goes down.
usage: better.py SEEDS SETS MODELS(|) SHARES OUT.pkl JOBS   (set name with * = all five sensors every time)"""
import sys,os,pickle,itertools,multiprocessing as mp_
H=os.path.dirname(os.path.abspath(__file__)); q={'__name__':'m','__file__':H+'/small_matrix.py'}; exec(open(H+'/small_matrix.py').read(),q); g=q['g']; np=g['np']; ET=g['ExtraTreesClassifier']; XG=g['XGBClassifier']
g['target']=g['failure_2020']; SETS={'simple':'TSQWD','five':'TSDPX','five+wear':'TSDPXW'}; NOW=['TSQWD']
UP={'W','X','QW','WQ'}; DOWN={'D'}
class Net:
    "optional pairwise products inside the model, blanks filled with the median"
    def __init__(s,mk,pairs=False,mono=False): s.mk,s.pairs,s.mono=mk,pairs,mono
    def x(s,X):
        X=np.where(np.isnan(X),s.med,X)
        return np.column_stack([X]+[X[:,i]*X[:,j] for i,j in itertools.combinations(range(X.shape[1]),2)]) if s.pairs else X
    def fit(s,X,y):
        s.med=np.nanmedian(X,0); n=list(NOW[0]); n+=[a+b for a,b in itertools.combinations(n,2)] if s.pairs else []
        s.m=s.mk(tuple(1 if a in UP else -1 if a in DOWN else 0 for a in n)) if s.mono else s.mk(); s.m.fit(s.x(X),y); return s
    def predict_proba(s,X): return s.m.predict_proba(s.x(X))
class Life:
    "tool-life part: the risk is never lower than the failure rate seen at this wear (a curve that can only go up)"
    def __init__(s,base,cap=None): s.b,s.cap=base,cap
    def fit(s,X,y):
        from sklearn.isotonic import IsotonicRegression
        s.k=NOW[0].index('W'); s.b.fit(X,y); s.i=IsotonicRegression(out_of_bounds='clip').fit(X[:,s.k],y) if not s.cap else g['LogisticRegression'](C=1e3).fit(X[X[:,s.k]>=s.cap][:,[s.k]],y[X[:,s.k]>=s.cap]); return s
    def predict_proba(s,X):
        w=X[:,s.k]; h=s.i.predict(w) if not s.cap else np.where(w>=s.cap,s.i.predict_proba(w[:,None])[:,1],0); p=np.maximum(s.b.predict_proba(X)[:,1],h); return np.column_stack([1-p,p])
et=lambda **k:(lambda:ET(**{**dict(n_estimators=150,min_samples_leaf=2,max_features=None,n_jobs=1,random_state=1),**k}))
xg=lambda **k:(lambda c=None:XG(**{**dict(n_estimators=300,max_depth=4,learning_rate=.05,min_child_weight=2,subsample=.8,colsample_bytree=.8,n_jobs=1,random_state=1),**({'monotone_constraints':c} if c else {}),**k}))
B=g['BASE']; B.update({'ET':lambda:Net(et()),'ET pairs':lambda:Net(et(),True),'ET pairs + tool life':lambda:Life(Net(et(),True)),'ET pairs + tool life LR':lambda:Life(Net(et(),True),195),'ET pairs':lambda:Net(et(),True),'ET pairs leaf5':lambda:Net(et(min_samples_leaf=5),True),'ET leaf5':lambda:Net(et(min_samples_leaf=5)),
'XGB':lambda:Net(xg()),'XGB pairs':lambda:Net(xg(),True),'XGB mono':lambda:Net(xg(),False,True),'XGB pairs mono':lambda:Net(xg(),True,True),'XGB100 pairs mono':lambda:Net(xg(n_estimators=100),True,True),'XGB pairs mono mcw10':lambda:Net(xg(min_child_weight=10,reg_lambda=5),True,True)})
B.update({'ET pairs 400':lambda:Net(et(n_estimators=400),True),'ET pairs leaf1':lambda:Net(et(min_samples_leaf=1),True),'ET pairs leaf3':lambda:Net(et(min_samples_leaf=3),True),
'ET pairs mf8':lambda:Net(et(max_features=8),True),'RF pairs':lambda:Net(lambda:g['RandomForestClassifier'](150,min_samples_leaf=3,max_features=8,n_jobs=1,random_state=1),True),
'LR pairs':lambda:Net(lambda:g['sc'](g['LogisticRegression'](max_iter=3000,C=10)),True),'DT pairs':lambda:Net(lambda:g['DecisionTreeClassifier'](max_depth=6,min_samples_leaf=5,random_state=1),True),
'CatBoost pairs':lambda:Net(lambda:g['cb'](iterations=600,depth=6),True)})
g['MIX'].update({'Vote ET pairs + XGB pairs mono':['ET pairs','XGB pairs mono'],'Vote ET + XGB mono':['ET','XGB mono']})
def go(a):
    s,ns,sh,j=a; NOW[0]=SETS[s.rstrip('*')]; return [(f'{s} | {o[0].split(" | ")[1]} | follow {sh:g}',*o[1:]) for o in q['go']((SETS[s.rstrip('*')]+('*' if s.endswith('*') else ''),ns,sh,j))]
if __name__=='__main__':
    J=[(s,k,a,b) for s in map(int,sys.argv[1].split(',')) for k,(a,b) in enumerate(g['StratifiedGroupKFold'](5,shuffle=True,random_state=s).split(np.zeros(g['N']),g['any_failure'],g['machine']),1)]
    with mp_.get_context('fork').Pool(int(sys.argv[6])) as p: O=sum(p.map(go,[(f,sys.argv[3].split('|'),float(h),j) for f in sys.argv[2].split(',') for h in sys.argv[4].split(',') for j in J],chunksize=1),[])
    pickle.dump(O,open(sys.argv[5],'wb'))
