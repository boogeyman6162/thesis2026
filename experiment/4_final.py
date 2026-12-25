from scheduler import *; import sys,pickle
D=Data('date'); seeds=[int(x) for x in sys.argv[1].split(',')]
def job(sd,k,tv,te):
    sch=fitsch(D,tv,'xgb'); det=fitdet(D,tv,'xgb'); Cv=run(D,sch,tv,20,20); s0=[]
    for a,b in StratifiedGroupKFold(4,shuffle=True,random_state=3000+k).split(tv,D.y[tv],D.g[tv]):
        q,c,s=ev(D,fitdet(D,tv[a],'xgb'),Cv,tv[b],1,1); s0.append(s[D.y[q]==0])
    s0=np.concatenate(s0); Ct=run(D,sch,te,20,20); q,c,s=ev(D,det,Ct,te,1,1); L,A=D.hist(te,Ct); return sd,k,q,c,s,{f:thr(s0,f) for f in(.005,.01,.02)},A[q]
J=[(sd,k,tv,te) for sd in seeds for k,(tv,te) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=sd).split(D.X,D.y,D.g),1)]
pickle.dump(Parallel(int(sys.argv[2]))(delayed(job)(*j) for j in J),open(f'final_{seeds[0]}.pkl','wb'))
