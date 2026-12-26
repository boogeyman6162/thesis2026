"usage: order part nparts jobs. Simple-rule schedule and an all-sensors reference; pooled out-of-fold scores, splits 61-63."
from lab import *; import lab,sys,pickle
def job(D,R,v,s,tr,te): f=fitv(D,tr,v); q,a=sc_(D,f,R,te); _,b=sc_(D,f,R,te,True); return v,s,q,a,b
if __name__=='__main__':
    od,p,n,nj=sys.argv[1],*map(int,sys.argv[2:]); D=prep(Data(od)); R=refresh(D,20,999); out=[]
    O=Parallel(nj)(delayed(lab_screen.job if 0 else job)(D,R,v,s,tr,te) for v in VV[p::n] for s in(61,62,63) for k,(tr,te) in splits(D,s))
    for v in VV[p::n]:
        for s in(61,62,63):
            w=[o for o in O if o[0]==v and o[1]==s]; q=np.concatenate([o[2] for o in w]); y=D.y[q]; t=D.det[q]==1
            for nm,j in(('rule',3),('ALL sensors',4)):
                x=np.concatenate([o[j] for o in w]); out.append(dict(v=v,s=s,view=nm,ap=average_precision_score(y,x),**{f'r{f}':(x>=thr(x[y==0],f))[t].mean() for f in(.0025,.005,.01,.02)}))
    pickle.dump(out,open(f'lab_{od}_{p}.pkl','wb'))
