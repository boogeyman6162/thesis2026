"XGBoost settings for the 6-column two-step design (splits 81,82). usage: part nparts"
import simple; from simple import *
P0=dict(n_estimators=300,max_depth=4,learning_rate=.05,min_child_weight=2,subsample=.8,colsample_bytree=.8)
G={'now':{},'depth3':dict(max_depth=3),'depth6':dict(max_depth=6),'depth3 mcw10 600':dict(max_depth=3,min_child_weight=10,n_estimators=600,learning_rate=.03),'100 trees':dict(n_estimators=100),'150 lr.03 d5 mcw5':dict(n_estimators=150,learning_rate=.03,max_depth=5,min_child_weight=5),'gamma1 lam5':dict(gamma=1,reg_lambda=5),
'forest boost 10x30':dict(num_parallel_tree=10,n_estimators=30,learning_rate=.15,max_depth=6,subsample=.6,colsample_bynode=.5,colsample_bytree=1),'forest boost 20x10':dict(num_parallel_tree=20,n_estimators=10,learning_rate=.3,max_depth=8,min_child_weight=1,subsample=.63,colsample_bynode=.5,colsample_bytree=1),'forest boost 10x60 d4':dict(num_parallel_tree=10,n_estimators=60,learning_rate=.1,max_depth=4,subsample=.6,colsample_bynode=.5,colsample_bytree=1),'one forest 200':dict(num_parallel_tree=200,n_estimators=1,learning_rate=1,max_depth=12,min_child_weight=.5,reg_lambda=.1,subsample=.63,colsample_bynode=.4,colsample_bytree=1)}
if __name__=='__main__':
    p,n=map(int,sys.argv[1:3]); D=prep('date'); O=[]; c=COL['6 physics']
    for s,k,tr,te in [(s,k,tr,te) for s in(81,82) for k,(tr,te) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=s).split(D.X,D.y,D.g),1)][p::n]:
        for g,v in G.items():
            simple.XGBClassifier=lambda v=v,**_:XGBClassifier(**{**P0,**v},n_jobs=1,random_state=1); m,_=fit(D,tr,c,True,[Bm,ALL]); a=two(D,m,tr[:0],c,True,0,ALL) if 0 else None; q,x,_=two(D,m,te,c,True,1e9,ALL); q,x,z=two(D,m,te,c,True,np.quantile(x,.9),ALL); O.append((g,s,q,x,np.where(z>2,0,1)))
            if g in('now','forest boost 10x30','forest boost 20x10','one forest 200'): q,x,z=two(D,m,te,c,True,-1e9,ALL); O.append((g+' ALL',s,q,x,z*0))
    pickle.dump(O,open(f'tx_{p}.pkl','wb'))
