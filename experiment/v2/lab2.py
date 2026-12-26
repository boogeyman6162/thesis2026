"Round 2 (splits 61-63, Date): random-forest variants, blends, and refresh caps. usage: part nparts"
from lab import *; import sys,pickle
RFH={'rf leaf2':{},'rf leaf1':dict(min_samples_leaf=1),'rf leaf5':dict(min_samples_leaf=5),'rf mf5':dict(max_features=5),'rf mf2':dict(max_features=2),'rf balanced':dict(class_weight='balanced_subsample'),'rf 10col':{}, 'rf half-sample':dict(max_samples=.5)}
lg=lambda p:np.log(np.clip(p,1e-4,1-1e-4)/(1-np.clip(p,1e-4,1-1e-4)))
def rf(X,y,sd=1,**k): p=dict(n_estimators=200,min_samples_leaf=2,n_jobs=1,random_state=sd); p.update(k); return RandomForestClassifier(**p).fit(fill(X),y)
def fit2(D,tr,v):
    d,ix=views(D,tr); yd=D.det[ix]; dg=D.d.Diagnostic.values[ix]
    if v in RFH: N=NM+(['torque','temp_age'] if '10col' in v else []); m=rf(M_(d,N),yd,**RFH[v]); return lambda e:P1(m,fill(M_(e,N)))
    if v=='per-mode own rf': ms=[rf(M_(d,n),(dg==k).astype(int),max_features=None,min_samples_leaf=5) for k,n in zip(MODES,EXP)]; return lambda e:1-np.prod([1-P1(m,fill(M_(e,n))) for m,n in zip(ms,EXP)],0)
    if v=='per-mode own xgb': return fitv(D,tr,'per-mode, own features')
    if v=='blend rf + per-mode own xgb': a,b=fit2(D,tr,'rf leaf2'),fit2(D,tr,'per-mode own xgb'); return lambda e:(lg(a(e))+lg(b(e)))/2
    if v=='blend rf + per-mode own rf': a,b=fit2(D,tr,'rf leaf2'),fit2(D,tr,'per-mode own rf'); return lambda e:(lg(a(e))+lg(b(e)))/2
V2=list(RFH)+['per-mode own rf','per-mode own xgb','blend rf + per-mode own xgb','blend rf + per-mode own rf']
if __name__=='__main__':
    p,n=map(int,sys.argv[1:]); D=prep(Data('date')); CS={f'cap{k}':refresh(D,k,999) for k in(8,12,20,30,50)}; CS['cap20/20']=refresh(D,20,20); out=[]
    for v in V2[p::n]:
        for s in(61,62,63):
            Z={k:[] for k in CS}; q=[]
            for k,(tr,te) in splits(D,s):
                f=fit2(D,tr,v)
                for c in CS: a,x=sc_(D,f,CS[c],te); Z[c].append(x)
                q.append(a)
            q=np.concatenate(q); y=D.y[q]; t=D.det[q]==1
            for c in CS: x=np.concatenate(Z[c]); out.append(dict(v=v,s=s,cap=c,ap=average_precision_score(y,x),**{f'r{f}':(x>=thr(x[y==0],f))[t].mean() for f in(.0025,.005,.01,.02)}))
    pickle.dump(out,open(f'lab2_{p}.pkl','wb'))
