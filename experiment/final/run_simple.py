"Final method with ONE random forest as detector (no per-failure forests), splits 71-75. usage: order part nparts"
import method; from method import *; import sys,pickle
def fit1(D,tr,phys=True,nt=150):
    d,ix=det_matrix(D,tr); N=SETS[phys][0]; a=RandomForestClassifier(nt*2,min_samples_leaf=2,n_jobs=1,random_state=1).fit(M(d,N),D.det[ix]); return lambda e:LG(P1(a,M(e,N)))
method.fit_detector=fit1
def one(D,s,k,tv,te):
    f=fit1(D,tv); m=fit_scheduler(D,tv); L=run_scheduler(D,np.sort(np.r_[tv,te]),m); z=[]
    for a,b in StratifiedGroupKFold(4,shuffle=True,random_state=3000+k).split(tv,D.y[tv],D.g[tv]): q,x=score(D,fit1(D,tv[a]),L,tv[b]); z.append(x[D.y[q]==0])
    q,x=score(D,f,L,te); z=np.concatenate(z); return 'FINAL but one random forest (8/7 columns)',s,0,k,q,x,L[q],{a:thr(z,a) for a in(.0025,.005,.01,.02)}
if __name__=='__main__':
    od,p,n=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); D=prep(od)
    J=[(s,k,tv,te) for s in(71,72,73,74,75) for k,(tv,te) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=s).split(D.X,D.y,D.g),1)][p::n]; pickle.dump([one(D,*j) for j in J],open(f'simple_{od}_{p}.pkl','wb'))
