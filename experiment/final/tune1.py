"Tuning on development splits 81-83 (Date). Detector x scheduler variants; thresholds here = pooled test normals (screening only). usage: part nparts"
from method import *; import sys,pickle
from xgboost import XGBClassifier
def dets(D,tr):
    N,E=SETS[True]; out={}; rf=lambda X,y,**k:RandomForestClassifier(n_jobs=1,**k).fit(X,y)
    d,ix=det_matrix(D,tr,1); d2,ix2=det_matrix(D,tr,2); dd={k:np.r_[d[k],d2[k]] for k in d}; ii=np.r_[ix,ix2]
    gen=lambda e,m,n=N:LG(P1(m,M(e,n)))
    a=rf(M(d,N),D.det[ix],n_estimators=300,min_samples_leaf=2,random_state=1); a2=rf(M(dd,N),D.det[ii],n_estimators=300,min_samples_leaf=4,random_state=1)
    ms=[rf(M(d,n),(D.dg[ix]==k).astype(int),n_estimators=150,min_samples_leaf=5,max_features=None,random_state=1) for k,n in zip(MODES,E)]
    m2=[rf(M(dd,n),(D.dg[ii]==k).astype(int),n_estimators=150,min_samples_leaf=10,max_features=None,random_state=1) for k,n in zip(MODES,E)]
    xs=[XGBClassifier(n_estimators=400,max_depth=4,learning_rate=.05,min_child_weight=2,subsample=.8,colsample_bytree=.8,n_jobs=1,random_state=s).fit(M(dd,N),D.det[ii]) for s in(1,2)]
    nor=lambda e,q:LG(1-np.prod([1-P1(m,M(e,n)) for m,n in zip(q,E)],0)); X=lambda e:np.mean([gen(e,x) for x in xs],0)
    return {'one RF':lambda e:gen(e,a),'5RF (now)':lambda e:(gen(e,a)+nor(e,ms))/2,'5RF two histories':lambda e:(gen(e,a2)+nor(e,m2))/2,'modes only':lambda e:nor(e,m2),'5RF+XGB':lambda e:(gen(e,a)+nor(e,ms)+X(e))/3,'all blended':lambda e:(gen(e,a)+gen(e,a2)+nor(e,ms)+nor(e,m2)+X(e))/5}
def reg(X,y,mono,seeds,mcw): return [XGBRegressor(n_estimators=150,max_depth=3,learning_rate=.05,min_child_weight=mcw,subsample=.7,n_jobs=1,random_state=s,**(dict(monotone_constraints=mono) if mono else {})).fit(X,y) for s in range(1,seeds+1)]
class Avg:
    def __init__(s,ms,b=0): s.ms,s.b=ms,b
    def predict(s,X): return np.mean([m.predict(X) for m in s.ms],0)-s.b
if __name__=='__main__':
    p,n=map(int,sys.argv[1:3]); D=prep('date'); O=[]
    for s,k,tv,te in [(s,k,tv,te) for s in(81,82,83) for k,(tv,te) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=s).split(D.X,D.y,D.g),1)][p::n]:
        F=dets(D,tv); P={}
        for H,rp in((10,4),(10,12),(5,12)):
            X,gA,gC=sch_matrix(D,tv,True,H,rp); 
            for mono,sd,mc,t in((None,1,60,'now'),((-1,0,0,0,0,0,0),4,60*rp//4,'mono4')):
                if rp==4 and t!='now': continue
                a,c=reg(X,gA,mono,sd,mc),reg(X,gC,None,sd,mc)
                for bA in(0,.02,.05):
                    for bC in(0,.05,9): P[f'H{H} r{rp} {t} A>{bA} C>{bC}']=run_scheduler(D,te,(Avg(a,bA),Avg(c,bC)))
        P['always B']=const(D,1)
        for q,C in P.items():
            for dn,f in F.items():
                if dn in('5RF (now)','all blended') or q in('H10 r4 now A>0 C>0','H10 r12 mono4 A>0.02 C>9','always B'): i,x=score(D,f,C,te); O.append((dn+' | '+q,s,i,x,C[i]))
        for dn,f in F.items(): i,x=score(D,f,P['always B'],te,True); O.append((dn+' | ALL 5 SENSORS',s,i,x,C[i]))
    pickle.dump(O,open(f'tune1_{p}.pkl','wb'))
