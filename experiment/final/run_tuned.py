"Confirmation of the tuned scheduler (switch to A only if gain>0.02, to C only if gain>0.05) on unused splits 91-95. usage: order part nparts"
import method; from method import *; import sys,pickle
FP=(.0025,.005,.01,.02); f5=method.fit_detector
def f1(D,tr,phys=True,nt=150):
    d,ix=det_matrix(D,tr); N=SETS[phys][0]; a=RandomForestClassifier(nt*2,min_samples_leaf=2,n_jobs=1,random_state=1).fit(M(d,N),D.det[ix]); return lambda e:LG(P1(a,M(e,N)))
class Shift:
    def __init__(s,m,b): s.m,s.b=m,b
    def predict(s,X): return s.m.predict(X)-s.b
def one(D,s,k,tv,te):
    out=[]; ev=np.sort(np.r_[tv,te]); inn=[(tv[a],tv[b]) for a,b in StratifiedGroupKFold(4,shuffle=True,random_state=3000+k).split(tv,D.y[tv],D.g[tv])]
    for nm,fd in(('5RF',f5),('1RF',f1)):
        method.fit_detector=fd; m=fit_scheduler(D,tv); f=fd(D,tv); g=[(fd(D,a),b) for a,b in inn]
        P={nm+' before tuning':run_scheduler(D,ev,m),nm+' TUNED':run_scheduler(D,ev,(Shift(m[0],.02),Shift(m[1],.05))),nm+' always B':const(D,1),nm+' ALL SENSORS':None}
        for n,C in P.items():
            fu=C is None; C=const(D,1) if fu else C; z=np.concatenate([x[D.y[q]==0] for q,x in(score(D,h,C,b,fu) for h,b in g)]); q,x=score(D,f,C,te,fu); out.append((n,s,0,k,q,x,C[q],{a:thr(z,a) for a in FP}))
    return out
if __name__=='__main__':
    od,p,n=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); D=prep(od); O=[]
    for s,k,tv,te in [(s,k,tv,te) for s in(91,92,93,94,95) for k,(tv,te) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=s).split(D.X,D.y,D.g),1)][p::n]: O+=one(D,s,k,tv,te)
    pickle.dump(O,open(f'tuned_{od}_{p}.pkl','wb'))
