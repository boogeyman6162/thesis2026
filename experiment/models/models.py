"""Other single models, ensembles and hybrids in the SAME 6-feature two-step design (Control B first).
Data, features and labels come from master_code/master_6_features.py. usage: models.py SEEDS(comma) NAMES(| separated or all) OUT.pkl JOBS"""
import sys,os,pickle,time,warnings; warnings.filterwarnings('ignore'); R=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','..')
exec(open(R+'/master_code/master_6_features.py').read().split('# 7. LEARN THE TWO LIMITS')[0].replace('FOLDER = "."','FOLDER = %r'%R))
from sklearn.ensemble import *; from sklearn.tree import DecisionTreeClassifier; from sklearn.linear_model import LogisticRegression; from sklearn.neighbors import KNeighborsClassifier; from sklearn.svm import SVC; from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline as mp; from sklearn.preprocessing import StandardScaler; from sklearn.impute import SimpleImputer; from lightgbm import LGBMClassifier; from catboost import CatBoostClassifier
LIMS=(.005,.01,.02); sc=lambda m:mp(SimpleImputer(strategy='median'),StandardScaler(),m); im=lambda m:mp(SimpleImputer(strategy='median'),m)
xg=lambda **k:XGBClassifier(**{**dict(n_estimators=100,max_depth=4,learning_rate=.05,min_child_weight=2,subsample=.8,colsample_bytree=.8,n_jobs=1,random_state=1),**k})
lg=lambda **k:LGBMClassifier(**{**dict(n_estimators=100,learning_rate=.05,num_leaves=15,min_child_samples=10,subsample=.8,subsample_freq=1,colsample_bytree=.8,n_jobs=1,random_state=1,verbose=-1),**k})
cb=lambda **k:CatBoostClassifier(**{**dict(iterations=300,learning_rate=.05,depth=5,thread_count=1,random_seed=1,verbose=0,allow_writing_files=False),**k})
rf=lambda K=RandomForestClassifier,**k:im(K(**{**dict(n_estimators=150,min_samples_leaf=2,n_jobs=1,random_state=1),**k}))
BASE={'XGBoost':xg,'XGBoost (300 trees)':lambda:xg(n_estimators=300),'XGBoost (depth 6)':lambda:xg(max_depth=6),'XGBoost (weighted)':lambda:xg(scale_pos_weight=5),
'LightGBM':lg,'LightGBM (300 trees)':lambda:lg(n_estimators=300),'LightGBM (31 leaves, reg)':lambda:lg(num_leaves=31,min_child_samples=30,reg_lambda=5),
'CatBoost':cb,'CatBoost (600 trees)':lambda:cb(iterations=600),'CatBoost (depth 7)':lambda:cb(depth=7),
'Random Forest':rf,'Random Forest (leaf 5)':lambda:rf(min_samples_leaf=5),'Random Forest (3 features)':lambda:rf(max_features=3),
'Extra Trees':lambda:rf(ExtraTreesClassifier),'Extra Trees (all features)':lambda:rf(ExtraTreesClassifier,max_features=None),
'Hist Gradient Boosting':lambda:HistGradientBoostingClassifier(max_iter=100,learning_rate=.05,random_state=1),'Gradient Boosting':lambda:im(GradientBoostingClassifier(n_estimators=150,max_depth=4,learning_rate=.05,subsample=.8,random_state=1)),
'AdaBoost':lambda:im(AdaBoostClassifier(DecisionTreeClassifier(max_depth=3),n_estimators=100,learning_rate=.3,random_state=1)),'Decision Tree':lambda:im(DecisionTreeClassifier(max_depth=6,min_samples_leaf=5,random_state=1)),
'Logistic Regression':lambda:sc(LogisticRegression(max_iter=1000)),'KNN':lambda:sc(KNeighborsClassifier(15,weights='distance')),'SVM (RBF)':lambda:sc(SVC(C=10,gamma='scale',random_state=1)),
'Neural Network (MLP)':lambda:sc(MLPClassifier((64,32),alpha=1e-3,early_stopping=False,max_iter=60,random_state=1))}
MIX={'Voting: XGB + RF':['XGBoost','Random Forest'],'Voting: XGB + LGBM + CatBoost':['XGBoost','LightGBM','CatBoost'],'Voting: XGB + RF + Extra Trees':['XGBoost','Random Forest','Extra Trees'],'Voting: XGB + RF + CatBoost':['XGBoost','Random Forest','CatBoost'],
'Hybrid: XGB + Neural Network':['XGBoost','Neural Network (MLP)'],'Hybrid: XGB + RF + Neural Network':['XGBoost','Random Forest','Neural Network (MLP)'],'Voting: all 6 trees models':['XGBoost','LightGBM','CatBoost','Random Forest','Extra Trees','Hist Gradient Boosting']}
STACK={'Stacking: XGB + RF + LGBM -> LogReg':['XGBoost','Random Forest','LightGBM']}
def prob(m,X):
    if hasattr(m,'predict_proba'): return m.predict_proba(X)[:,1].astype(float)
    return 1/(1+np.exp(-m.decision_function(X)))
def XY(rows): return np.vstack([make_features(rows,False,TRAIN_LAST[rows]),make_features(rows,True,TRAIN_LAST[rows])]),np.tile(target[rows],2)
def inspect_fast(P,rows,cut):
    "same rule as inspect(), but re-scores a machine only after new temperatures; P(X) -> probability"
    o=rows[np.lexsort((rows,))]; first=position[o]==0; fr=dict(zip(machine[o[first]],o[first])); q=o[~first]; last=np.array([fr[g] for g in machine[q]]); s=P(make_features(q,False,last)); n=np.full(len(q),2)
    if not np.isfinite(cut): return q,s,n
    s2=P(make_features(q,True,last)); start=np.zeros(len(q),bool); todo=np.ones(len(q),bool); fin=s.copy()
    while True:
        r=np.flatnonzero(todo&(s>cut)); 
        if not len(r): break
        _,i=np.unique(machine[q[r]],return_index=True); hit=r[i]; fin[hit]=s2[hit]; n[hit]=5; todo[hit]=False; h=dict(zip(machine[q[hit]],hit)); re=np.zeros(len(q),bool); at=np.array([h.get(g,-1) for g in machine[q]])
        ix=np.arange(len(q)); todo&=~((at>=0)&(ix<at)); re=todo&(at>=0)&(ix>at)
        if re.any(): last[re]=q[at[re]]; s[re]=P(make_features(q[re],False,last[re])); fin[re]=s[re]
    return q,fin,n
def job(seed,fold,tr,te,names):
    inn=[(tr[i],tr[j]) for i,j in StratifiedGroupKFold(4,shuffle=True,random_state=3000+fold).split(tr,any_failure[tr],machine[tr])]; sets=[tr]+[i for i,_ in inn]; M={}; out=[]; tm={}
    def base(nm):
        if nm not in M: t=time.time(); M[nm]=[BASE[nm]().fit(*XY(r)) for r in sets]; tm[nm]=time.time()-t
        return M[nm]
    for nm in names:
        t=time.time()
        if nm in BASE: b=base(nm); PS=[lambda X,m=m:prob(m,X) for m in b]
        elif nm in MIX: bs=[base(k) for k in MIX[nm]]; PS=[lambda X,k=k:np.mean([prob(b[k],X) for b in bs],0) for k in range(5)]
        else:
            ks=STACK[nm]; bs=[base(k) for k in ks]; PS=[]
            for k,r in enumerate(sets):
                X,y=XY(r); Z=np.zeros((len(y),len(ks))); g2=np.tile(machine[r],2)
                for a,b in StratifiedGroupKFold(4,shuffle=True,random_state=7).split(X,y,g2):
                    for c,kk in enumerate(ks): Z[b,c]=prob(BASE[kk]().fit(X[a],y[a]),X[b])
                L=LogisticRegression(max_iter=1000).fit(Z,y); PS.append(lambda X,L=L,k=k:L.predict_proba(np.column_stack([prob(b[k],X) for b in bs]))[:,1])
        cut=np.quantile(np.concatenate([inspect_fast(P,b,np.inf)[1] for P,(_,b) in zip(PS[1:],inn)]),1-SUSPICIOUS_SHARE); z=[]
        for P,(_,b) in zip(PS[1:],inn): q,s,_n=inspect_fast(P,b,cut); z.append(s[any_failure[q]==0])
        z=np.sort(np.concatenate(z))[::-1]; q,s,n=inspect_fast(PS[0],te,cut); out.append((nm,seed,fold,q,s,n,{f:s>z[int(f*len(z))] for f in LIMS},time.time()-t))
    return out
if __name__=='__main__':
    from joblib import Parallel,delayed
    seeds=[int(x) for x in sys.argv[1].split(',')]; al=[*BASE,*MIX,*STACK]; names=al if sys.argv[2]=='all' else sys.argv[2].split('|'); J=[(s,k,tr,te) for s in seeds for k,(tr,te) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=s).split(np.zeros(N),any_failure,machine),1)]
    if len(sys.argv)>5: J=J[:int(sys.argv[5])]
    import cloudpickle
    ctx=__import__('multiprocessing').get_context('fork'); 
    with ctx.Pool(int(sys.argv[4])) as p: O=sum(p.starmap(job,[(*j,names) for j in J],chunksize=1),[])
    pickle.dump(O,open(sys.argv[3],'wb'))
    r=pd.DataFrame([(o[0],o[7]) for o in O],columns=['m','sec']).groupby('m',sort=False).sec.mean(); print(r.round(1).to_dict())
