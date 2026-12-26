"""XGBoost only, missing values left as NaN.
Two-step inspection, ONE model: measure speed+torque (Control B); if the model is suspicious, measure more in the same inspection.
usage: order part nparts seeds out"""
import method; from method import prep,fixed,const,fit_scheduler,run_scheduler; from data import *; import sys,pickle
from xgboost import XGBClassifier
FP=(.005,.01,.02); Bm=np.array([0,0,1,1,0],bool); BA=np.array([1,1,1,1,0],bool); ALL=np.ones(5,bool); CTL=[np.array(m,bool) for m in MASK]
COL={'8 physics':['speed','wear','L','M','H','dT','power','strain'],'6 physics':['speed','wear','type','dT','power','strain'],'6 raw':['air','process','speed','torque','wear','type']}
def feats(D,i,mask,st,cols,hist=True):
    "mask: sensors measured now; st: row of the last temperature reading before i (-1 none); no history -> NaN"
    m=np.broadcast_to(mask,(len(i),5)); N=np.where(m,D.X[i],np.nan); air,pr,sp,tq,w=N.T.copy()
    if hist: k=st>=0; j=np.maximum(st,0); air=np.where(m[:,0],air,np.where(k,D.X[j,0],np.nan)); pr=np.where(m[:,1],pr,np.where(k,D.X[j,1],np.nan)); w=np.where(m[:,4],w,D.cum[i])
    T=D.type[i]; d=dict(air=air,process=pr,speed=sp,torque=tq,wear=w,L=T[:,0],M=T[:,1],H=T[:,2],type=T@np.array([0,1,2.]),dT=pr-air,power=tq*sp*2*np.pi/60,strain=tq*w); return np.column_stack([d[c] for c in cols])
def lastT(D,read):
    "last earlier row with temperatures read; first inspection of a machine always reads them"
    r=read|(D.pos==0); idx=np.where(r,np.arange(len(r)),-1); L=np.maximum.accumulate(idx); out=np.full(len(r),-1); out[1:]=L[:-1]; out[D.pos==0]=-1; return out
def fit(D,tr,cols,hist,views,seed=1):
    st=lastT(D,np.random.default_rng(seed).random(len(D.X))<.15); X=np.vstack([feats(D,tr,v,st[tr],cols,hist) for v in views]); y=np.tile(D.det[tr],len(views))
    return XGBClassifier(n_estimators=300,max_depth=4,learning_rate=.05,min_child_weight=2,subsample=.8,colsample_bytree=.8,n_jobs=1,random_state=1).fit(X,y),X.shape
sc=lambda m,X:m.predict(X,output_margin=True)
def two(D,m,idx,cols,hist,cut,more):
    "closed loop; returns final score and number of sensors measured"
    x=np.zeros(len(D.X)); n=np.full(len(D.X),2); st=np.full(len(D.X),-1); s1=np.zeros(len(D.X))
    for t,i in D.steps(idx):
        if t==0: st[i]=-1; prev=None; n[i]=more.sum(); last=i.copy(); x[i]=-99; own=dict(zip(D.g[i],i)); continue
        st[i]=[own[g] for g in D.g[i]]; a=sc(m,feats(D,i,Bm,st[i],cols,hist)); s1[i]=a; x[i]=a; k=i[a>=cut]
        if len(k):
            x[k]=sc(m,feats(D,k,more,st[k],cols,hist)); n[k]=more.sum()
            for r in k: own[D.g[r]]=r
    q=idx[D.pos[idx]>0]; return q,x[q],n[q]
def one(D,s,k,tv,te,quick):
    out=[]; inn=[(tv[a],tv[b]) for a,b in StratifiedGroupKFold(4,shuffle=True,random_state=3000+k).split(tv,D.y[tv],D.g[tv])]
    add=lambda nm,q,x,n,z,sh:out.append((nm,s,0,k,q,x,n,{f:thr(z,f) for f in FP},sh))
    Dn=[('6 physics',True,'B+temps',BA),('6 physics',True,'B+all',ALL),('6 physics',False,'B+all',ALL),('8 physics',True,'B+temps',BA),('6 raw',True,'B+temps',BA),('6 raw',False,'B+all',ALL)]
    for cn,h,mn,more in Dn:
        cols=COL[cn]; V=[Bm,more]; m,sh=fit(D,tv,cols,h,V); g=[(fit(D,a,cols,h,V)[0],b) for a,b in inn]; b1=[two(D,mm,b,cols,h,1e9,more) for mm,b in g]; allb=np.concatenate([x for _,x,_ in b1]); tag=f'{cn}, {"history" if h else "no history"}'
        q,x,n=two(D,m,te,cols,h,1e9,more); add(f'{tag} | detector only, always B',q,x,n,np.concatenate([x[D.y[q]==0] for q,x,_ in b1]),sh)
        for p in(.05,.1,.2,.3): cut=np.quantile(allb,1-p); z=[two(D,mm,b,cols,h,cut,more) for mm,b in g]; q,x,n=two(D,m,te,cols,h,cut,more); add(f'{tag} | TWO-STEP {mn} top {int(p*100)}%',q,x,n,np.concatenate([x[D.y[q]==0] for q,x,_ in z]),sh)
        q=te[D.pos[te]>0]; o=np.full(len(D.X),-1); z=np.concatenate([sc(mm,feats(D,b[(D.pos[b]>0)&(D.y[b]==0)],ALL,o[:((D.pos[b]>0)&(D.y[b]==0)).sum()],cols,h)) for mm,b in [(fit(D,a,cols,h,[ALL])[0],b) for a,b in inn]])
        add(f'{tag} | all 5 sensors always',q,sc(fit(D,tv,cols,h,[ALL])[0],feats(D,q,ALL,o[:len(q)],cols,h)),np.full(len(q),5),z,(len(tv),len(cols)))
    # next-Control designs with a single XGBoost detector
    def fx(D,tr,phys=True,nt=0):
        d,ix=method.det_matrix(D,tr); N=['speed','wear','L','M','H','dT','power','strain']; m=XGBClassifier(n_estimators=300,max_depth=4,learning_rate=.05,min_child_weight=2,subsample=.8,colsample_bytree=.8,n_jobs=1,random_state=1).fit(np.column_stack([d[c] for c in N]),D.det[ix]); return lambda e:sc(m,np.column_stack([e[c] for c in N]))
    method.fit_detector=fx; f=fx(D,tv); g=[(fx(D,a),b) for a,b in inn]; L=run_scheduler(D,np.sort(np.r_[tv,te]),fit_scheduler(D,tv))
    for nm,C in(('scheduler (next Control)',L),('fixed B, A every 21',fixed(D,21,1)),('rotate A,B,C',np.where(D.pos==0,0,D.pos%3))):
        z=np.concatenate([x[D.y[q]==0] for q,x in(method.score(D,h,C,b) for h,b in g)]); q,x=method.score(D,f,C,te); add('XGB detector + '+nm,q,x,np.array([3,2,2])[C[q]],z,(4*len(tv),8))
    return out
if __name__=='__main__':
    od,p,n=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); D=prep(od); O=[]
    for s,k,tv,te in [(s,k,tv,te) for s in eval(sys.argv[4]) for k,(tv,te) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=s).split(D.X,D.y,D.g),1)][p::n]: O+=one(D,s,k,tv,te,0)
    pickle.dump(O,open(f'{sys.argv[5]}_{od}_{p}.pkl','wb'))
