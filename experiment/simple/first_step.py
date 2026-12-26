"Which Control should be measured first? Two-step design starting with A, B or C (splits 101-105, Date). usage: part nparts"
import simple,confirm; from confirm import *
p,n=int(sys.argv[1]),int(sys.argv[2]); D=prep('date'); O=[]; c=COL['6 physics']
for s,k,tv,te in [(s,k,tv,te) for s in(101,102,103,104,105) for k,(tv,te) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=s).split(D.X,D.y,D.g),1)][p::n]:
    inn=[(tv[a],tv[b]) for a,b in StratifiedGroupKFold(4,shuffle=True,random_state=3000+k).split(tv,D.y[tv],D.g[tv])]
    for nm,F in zip('ABC',CTL):
        simple.Bm=F; m,sh=fit(D,tv,c,True,[F,ALL]); g=[(fit(D,a,c,True,[F,ALL])[0],b) for a,b in inn]; R=[two(D,mm,b,c,True,1e9,ALL) for mm,b in g]; ab=np.concatenate([x for _,x,_ in R])
        for w,u in(('only this Control',1e9),('+ all when top 10% suspicious',np.quantile(ab,.9))):
            q,x,e=two(D,m,te,c,True,u,ALL); z=np.concatenate([x_[D.y[q_]==0] for q_,x_,_ in [two(D,mm,b,c,True,u,ALL) for mm,b in g]]); O.append((f'first {nm} {w}',s,0,k,q,x,np.where(e==5,5,F.sum()),{f:thr(z,f) for f in FP},sh))
pickle.dump(O,open(f'first_date_{p}.pkl','wb'))
