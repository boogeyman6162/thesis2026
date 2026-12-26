"One-time check of the simple design on unused splits 101-105. usage: order part nparts"
import simple,method; from simple import *
P=dict(n_estimators=100,max_depth=4,learning_rate=.05,min_child_weight=2,subsample=.8,colsample_bytree=.8,n_jobs=1,random_state=1)
simple.XGBClassifier=lambda **_:XGBClassifier(**P)
def rnd(D,m,idx,cols,p,seed):
    "same number of follow-ups, but chosen at random"
    f=np.random.default_rng(seed).random(len(D.X))<p; q=idx[D.pos[idx]>0]; st=lastT(D,f)[q]; x=sc(m,feats(D,q,Bm,st,cols)); k=f[q]; x[k]=sc(m,feats(D,q[k],ALL,st[k],cols)); return q,x,np.where(k,5,2)
def one(D,s,k,tv,te):
    out=[]; inn=[(tv[a],tv[b]) for a,b in StratifiedGroupKFold(4,shuffle=True,random_state=3000+k).split(tv,D.y[tv],D.g[tv])]; nz=lambda R:np.concatenate([x[D.y[q]==0] for q,x,_ in R])
    def add(nm,r,R,sh): z=nz(R); out.append((nm,s,0,k,*r,{f:thr(z,f) for f in FP},sh))
    for cn,h,ps in(('6 physics',True,(.05,.1,.15,.2)),('6 physics',False,(.2,.25)),('6 raw',True,(.1,))):
        c=COL[cn]; m,sh=fit(D,tv,c,h,[Bm,ALL]); g=[(fit(D,a,c,h,[Bm,ALL])[0],b) for a,b in inn]; t=cn+(' + history' if h else ', NO history/machine'); R=[two(D,mm,b,c,h,1e9,ALL) for mm,b in g]; ab=np.concatenate([x for _,x,_ in R]); add(t+' | detector, always B',two(D,m,te,c,h,1e9,ALL),R,sh)
        for p in ps: u=np.quantile(ab,1-p); add(f'{t} | TWO-STEP {int(p*100)}%',two(D,m,te,c,h,u,ALL),[two(D,mm,b,c,h,u,ALL) for mm,b in g],sh)
        if cn=='6 physics' and h: add(t+' | random 10% follow-up',rnd(D,m,te,c,.1,5),[rnd(D,mm,b,c,.1,5) for mm,b in g],sh)
        if h: add(t+' | ALL 5 always',two(D,m,te,c,h,-1e9,ALL),[two(D,mm,b,c,h,-1e9,ALL) for mm,b in g],sh)
    def fx(D,tr,phys=True,nt=0):
        d,ix=method.det_matrix(D,tr); d['type']=d['M']+2*d['H']; m=XGBClassifier(**P).fit(np.column_stack([d[c] for c in COL['6 physics']]),D.det[ix]); return lambda e:sc(m,np.column_stack([{**e,'type':e['M']+2*e['H']}[c] for c in COL['6 physics']]))
    method.fit_detector=fx; f=fx(D,tv); g=[(fx(D,a),b) for a,b in inn]; L=run_scheduler(D,np.sort(np.r_[tv,te]),fit_scheduler(D,tv)); S_=lambda h,b:(lambda q,x:(q,x,np.array([3,2,2])[L[q]]))(*method.score(D,h,L,b)); add('XGB detector + XGB next-Control scheduler',S_(f,te),[S_(h,b) for h,b in g],(4*len(tv),6))
    return out
if __name__=='__main__':
    od,p,n=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); D=prep(od); O=[]
    for s,k,tv,te in [(s,k,tv,te) for s in(101,102,103,104,105) for k,(tv,te) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=s).split(D.X,D.y,D.g),1)][p::n]: O+=one(D,s,k,tv,te)
    pickle.dump(O,open(f'conf_{od}_{p}.pkl','wb'))
