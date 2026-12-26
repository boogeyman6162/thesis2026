"Screen: out-of-fold scores, recall at 0.5/1/2% false alarms, 3 repeated splits. usage: order part nparts jobs"
from simplify import *; import sys,pickle
od,p,n,nj=sys.argv[1],*map(int,sys.argv[2:5]); D=prep(Data(od)); R=refresh(D,20,999); names=list(V)[p::n]
def job(v,s,tr,te): m,nr=fit(D,tr,v,R); q,sc=score(D,m,v,R,te); return v,s,q,sc,nr
O=Parallel(nj)(delayed(job)(v,s,tr,te) for v in names for s in(31,32,33) for k,(tr,te) in splits(D,s)); out=[]
for v in names:
    for s in(31,32,33):
        q=np.concatenate([o[2] for o in O if o[:2]==(v,s)]); sc=np.concatenate([o[3] for o in O if o[:2]==(v,s)]); d={'v':v,'order':od,'s':s,'cols':len(V[v][1]),'rows':np.mean([o[4] for o in O if o[:2]==(v,s)]),'ap':average_precision_score(D.y[q],sc)}
        for f in(.005,.01,.02): d[f'r{f}']=(sc>=thr(sc[D.y[q]==0],f))[D.det[q]==1].mean()
        out.append(d)
pickle.dump(out,open(f'screen_{od}_{p}.pkl','wb'))
