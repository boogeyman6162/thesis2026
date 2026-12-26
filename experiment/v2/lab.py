"Detector search. Same features/views as the final small design; only the learner or training target changes."
from simplify import *
from sklearn.ensemble import RandomForestClassifier,ExtraTreesClassifier,HistGradientBoostingClassifier
NM=['speed','wear','L','M','H','dT','power','strain']; MODES=['Heat Dissipation Failure','Power Failure','Overstrain Failure','Tool Wear Failure']
EXP=[['dT','speed'],['power'],['strain','L','M','H'],['wear']]
def views(D,tr,sd=1):
    C=rs(D,sd); L,A=D.hist(tr,C); o=[cols(D,tr,np.full(len(tr),c),L[tr],A[tr]) for c in range(3)]+[cols(D,tr,np.zeros(len(tr),int),L[tr],A[tr],True)]
    return {k:np.concatenate([d[k] for d in o]) for k in o[0]},np.tile(tr,4)
def M_(d,names): return np.column_stack([d[k] for k in names])
def X_(X,Y,sd=1,**k): p=dict(n_estimators=300,max_depth=4,learning_rate=.05,subsample=.8,colsample_bytree=.8,min_child_weight=1,n_jobs=1,random_state=sd,eval_metric='logloss'); p.update(k); return XGBClassifier(**p).fit(X,Y)
P1=lambda m,X:m.predict_proba(X)[:,1]
fill=lambda X:np.nan_to_num(X,nan=-1)
def fitv(D,tr,v,sd=1):
    d,ix=views(D,tr,sd); X=M_(d,NM); y=D.y[ix]; yd=D.det[ix]; dg=D.d.Diagnostic.values[ix]
    if v=='xgb (current)': m=X_(X,y); return lambda e:P1(m,M_(e,NM))
    if v=='xgb, no RNF in target': m=X_(X,yd); return lambda e:P1(m,M_(e,NM))
    if v.startswith('xgb hp'): m=X_(X,yd,**HP[v]); return lambda e:P1(m,M_(e,NM))
    if v=='xgb bag5': ms=[X_(X,yd,s) for s in range(5)]; return lambda e:np.mean([P1(m,M_(e,NM)) for m in ms],0)
    if v=='per-mode, all features': ms=[X_(X,(dg==k).astype(int)) for k in MODES]; return lambda e:1-np.prod([1-P1(m,M_(e,NM)) for m in ms],0)
    if v=='per-mode, own features': ms=[X_(M_(d,n),(dg==k).astype(int),max_depth=3,colsample_bytree=1.) for k,n in zip(MODES,EXP)]; return lambda e:1-np.prod([1-P1(m,M_(e,n)) for m,n in zip(ms,EXP)],0)
    if v=='multiclass':
        t=np.select([dg==k for k in MODES],[1,2,3,4],0); m=X_(X,t); return lambda e:1-m.predict_proba(M_(e,NM))[:,0]
    if v=='random forest': m=RandomForestClassifier(300,min_samples_leaf=2,n_jobs=1,random_state=1).fit(fill(X),yd); return lambda e:P1(m,fill(M_(e,NM)))
    if v=='extra trees': m=ExtraTreesClassifier(300,min_samples_leaf=2,n_jobs=1,random_state=1).fit(fill(X),yd); return lambda e:P1(m,fill(M_(e,NM)))
    if v=='hist gb': m=HistGradientBoostingClassifier(max_iter=200,learning_rate=.05,random_state=1).fit(X,yd); return lambda e:P1(m,M_(e,NM))
    if v=='blend xgb+rf+permode': fs=[fitv(D,tr,k,sd) for k in('xgb, no RNF in target','random forest','per-mode, all features')]; lg=lambda p:np.log(np.clip(p,1e-5,1-1e-5)/(1-np.clip(p,1e-5,1-1e-5))); return lambda e:np.mean([lg(f(e)) for f in fs],0)
HP={'xgb hp d3':dict(max_depth=3,n_estimators=400),'xgb hp d6':dict(max_depth=6),'xgb hp slow800':dict(n_estimators=800,learning_rate=.03),'xgb hp mcw5':dict(min_child_weight=5),'xgb hp short150':dict(n_estimators=150),'xgb hp posw5':dict(scale_pos_weight=5),'xgb hp reg':dict(reg_lambda=5,gamma=.5),'xgb hp allcols':dict(colsample_bytree=1.,subsample=1.)}
VV=['xgb (current)','xgb, no RNF in target','xgb bag5','per-mode, all features','per-mode, own features','multiclass','random forest','extra trees','hist gb','blend xgb+rf+permode',*HP]
def sc_(D,f,C,idx,full=False): L,A=D.hist(idx,C); q=idx[D.pos[idx]>0]; return q,f(cols(D,q,C[q],L[q],A[q],full))
