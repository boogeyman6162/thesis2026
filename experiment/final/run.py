"Final test on splits never used before (71-75). usage: order part nparts"
from method import *; import sys,pickle
FP=(.0025,.005,.01,.02)
def one(D,s,k,tv,te):
    out=[]; inner=[(tv[a],tv[b]) for a,b in StratifiedGroupKFold(4,shuffle=True,random_state=3000+k).split(tv,D.y[tv],D.g[tv])]
    for ph in(True,False):
        f=fit_detector(D,tv,ph); g=[(fit_detector(D,a,ph),b) for a,b in inner]; m=fit_scheduler(D,tv,ph); every=np.sort(np.r_[tv,te]); L=run_scheduler(D,every,m,ph)
        P={'PROPOSED look-ahead scheduler':[L]}
        if ph: P.update({'fixed: B, with A every 21':[fixed(D,21,o) for o in range(5)],'random Control':[rand(D,o) for o in range(3)],'always B':[const(D,1)],'always C':[const(D,2)],'ALL five sensors (upper reference)':[None]})
        else: P={'PROPOSED, no physics features':[L],'random Control, no physics':[rand(D,o) for o in range(3)]}
        for n,Cs in P.items():
            for o,C in enumerate(Cs):
                fu=C is None; C=const(D,1) if fu else C; z=np.concatenate([x[D.y[q]==0] for q,x in (score(D,h,C,b,fu) for h,b in g)]); q,x=score(D,f,C,te,fu); out.append((n,s,o,k,q,x,C[q],{a:thr(z,a) for a in FP}))
    return out
if __name__=='__main__':
    od,p,n=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); D=prep(od); O=[]
    for s,k,tv,te in [(s,k,tv,te) for s in(71,72,73,74,75) for k,(tv,te) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=s).split(D.X,D.y,D.g),1)][p::n]: O+=one(D,s,k,tv,te)
    pickle.dump(O,open(f'final_{od}_{p}.pkl','wb'))
