"""Gap version (Type, Speed, Torque, Wear, Gap) plus one easy column, always with two-step sensing.
age: inspections since the temperatures were measured. load: torque x wear. power: torque x speed.
raw: the six original AI4I columns.  gap: Type, Process-Air gap, Speed, Torque, Wear.  raw+gap: both.
usage: easy_features.py SEEDS SETS(comma) MODELS(| or all) OUT.pkl JOBS"""
import sys,os,pickle,multiprocessing as mp_
H=os.path.dirname(os.path.abspath(__file__)); g={'__name__':'m','__file__':H+'/models.py'}; exec(open(H+'/models.py').read(),g); np=g['np']; mine=g['make_features']
B,M,xg,lg,cb,rf,sc=[g[k] for k in('BASE','MIX','xg','lg','cb','rf','sc')]
def cols(rows,full,last):
    k=last>=0; l=np.maximum(last,0)
    if full: A,P,W=g['air'][rows],g['process'][rows],g['wear'][rows]
    else: A,P,W=np.where(k,g['air'][l],np.nan),np.where(k,g['process'][l],np.nan),g['wear_counted'][rows]
    t=g['type_code'][rows]; return dict(T=t,l=(t==0)*1.,m=(t==1)*1.,h=(t==2)*1.,A=A,P=P,D=P-A,S=g['speed'][rows],Q=g['torque'][rows],W=W,L=g['torque'][rows]*W,H=g['torque'][rows]*g['speed'][rows]*2*np.pi/60,G=np.zeros(len(rows)) if full else np.where(k,rows-last,np.nan))
mk=lambda names:lambda r,f,l:(lambda c:np.column_stack([c[n] for n in names]))(cols(r,f,l))
SETS={'raw':mk('TAPSQW'),'gap':mk('TDSQW'),'raw+gap':mk('TAPDSQW'),'mine':mine,
'gap onehot':mk('lmhDSQW'),'gap no type':mk('DSQW'),'gap+age':mk('TDSQWG'),'gap+load':mk('TDSQWL'),'gap+power':mk('TDSQWH'),'gap+load+age':mk('TDSQWLG'),'gap+load+power':mk('TDSQWLH'),'gap+load-wear':mk('TDSQL')}
mlp=lambda h,a,n:(lambda:sc(g['MLPClassifier'](h,alpha=a,max_iter=n,learning_rate_init=.003,random_state=1)))
B.update({'XGB 600 d6':lambda:xg(n_estimators=600,max_depth=6),'XGB 600 d4':lambda:xg(n_estimators=600),'XGB 300 d6 cost30':lambda:xg(n_estimators=300,max_depth=6,scale_pos_weight=30),
'LGBM 1000':lambda:lg(n_estimators=1000,learning_rate=.03),'CatBoost 1000 d6':lambda:cb(iterations=1000,depth=6),
'SVM C100':lambda:sc(g['SVC'](C=100,gamma=.3)),'SVM C1000':lambda:sc(g['SVC'](C=1000,gamma=.15)),'SVM C1000 g.5':lambda:sc(g['SVC'](C=1000,gamma=.5)),
'MLP 64-64':mlp((64,64),1e-2,60),'MLP 128-64':mlp((128,64),1e-1,60)})
et=lambda **k:(lambda:rf(g['ExtraTreesClassifier'],**{'max_features':None,**k}))
B.update({'ET leaf1':et(min_samples_leaf=1),'ET leaf3':et(min_samples_leaf=3),'ET 400':et(n_estimators=400),'ET balanced':et(class_weight='balanced'),'ET leaf1 balanced':et(min_samples_leaf=1,class_weight='balanced')})
B.update({'XGB monotone':lambda:xg(n_estimators=300,monotone_constraints='(-1,-1,0,0,1)'),'XGB 300':lambda:xg(n_estimators=300)})
M.update({'Vote: ET + CatBoost':['Extra Trees (all features)','CatBoost 1000 d6'],'Vote: ET + XGB':['Extra Trees (all features)','XGB 600 d6'],'Vote: ET + LGBM + CatBoost':['Extra Trees (all features)','LGBM 1000','CatBoost 1000 d6'],'Vote: CatBoost + MLP':['CatBoost 1000 d6','MLP 64-64'],'Vote: CatBoost + LGBM + MLP':['CatBoost 1000 d6','LGBM 1000','MLP 64-64'],'Vote: CatBoost + MLP + SVM':['CatBoost 1000 d6','MLP 64-64','SVM C100']})
ALL=['XGBoost','XGB 600 d6','XGB 600 d4','XGB 300 d6 cost30','LGBM 1000','CatBoost 1000 d6','Random Forest','Extra Trees (all features)','SVM C100','SVM C1000','SVM C1000 g.5','MLP 64-64','MLP 128-64','Vote: CatBoost + MLP','Vote: CatBoost + LGBM + MLP','Vote: CatBoost + MLP + SVM']
g['LIMS']=(.005,.01,.0125,.015,.02); XY0=g['XY']
def go(a):
    s,ns,j=a; full=s.endswith('*'); f=SETS[s.rstrip('*')]   # * = all five sensors every time
    g['make_features']=(lambda r,x,l:f(r,True,l)) if full else f; g['XY']=(lambda r:(f(r,True,g['TRAIN_LAST'][r]),g['target'][r])) if full else XY0
    return [(s+' | '+o[0],*o[1:]) for o in g['job'](*j,ns)]
if __name__=='__main__':
    ns=ALL if sys.argv[3]=='all' else sys.argv[3].split('|')
    J=[(s,k,a,b) for s in map(int,sys.argv[1].split(',')) for k,(a,b) in enumerate(g['StratifiedGroupKFold'](5,shuffle=True,random_state=s).split(np.zeros(g['N']),g['any_failure'],g['machine']),1)]
    with mp_.get_context('fork').Pool(int(sys.argv[5])) as p: O=sum(p.map(go,[(f,ns,j) for f in sys.argv[2].split(',') for j in J],chunksize=1),[])
    pickle.dump(O,open(sys.argv[4],'wb'))
