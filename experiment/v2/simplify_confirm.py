"Confirm finalists: threshold from inner 4-fold training machines only, five splits not used in the screen. usage: order jobs"
from simplify import *; import sys
od,nj=sys.argv[1],int(sys.argv[2]); D=prep(Data(od)); R=refresh(D,20,999); FP=(.005,.01,.02); SD=(41,42,43,44,45)
N=['16x base (current)','2x base','1x own base','2x 8 columns (no temp_age,torque)','1x 8 columns (no temp_age,torque)','1x 7 columns (strain/limit)','2x no physics (air,process)']
def job(v,s,k,tv,te):
    z=[]
    for a,b in StratifiedGroupKFold(4,shuffle=True,random_state=3000+k).split(tv,D.y[tv],D.g[tv]): q,sc=score(D,fit(D,tv[a],v,R)[0],v,R,tv[b]); z.append(sc[D.y[q]==0])
    q,sc=score(D,fit(D,tv,v,R)[0],v,R,te); z=np.concatenate(z); return v,s,q,sc,{f:thr(z,f) for f in FP}
O=Parallel(nj)(delayed(job)(v,s,k,*x) for v in N for s in SD for k,x in splits(D,s))
t=pd.DataFrame([dict(v=v,target=f,s=s,**summ(D,[(q,R[q],sc,t[f]) for a,b,q,sc,t in O if a==v and b==s])) for v in N for f in FP for s in SD])
b=t[t.v==N[0]].set_index(['target','s']).rec; t['diff']=[r.rec-b[r.target,r.s] for r in t.itertuples()]
g=t.groupby(['target','v'],sort=False); print('TEST',od); print((pd.concat([g[['rec','allrec','fpr','acc']].mean(),g['diff'].agg(['mean','min','max'])],axis=1)*100).round(2).to_string())
