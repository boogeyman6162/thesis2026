from method import *; import sys
od=sys.argv[1]; D=prep(Data(od)); FP=(.005,.0075,.01,.0125,.015,.02); R=refresh(D,20,999)
def job(ph,sd,k,tv,te):
    P={**BASE,'full':4,'phys':ph}; z=[]
    for a,b in StratifiedGroupKFold(4,shuffle=True,random_state=3000+k).split(tv,D.y[tv],D.g[tv]): q,c,s=ev(D,fitdet(D,tv[a],P),R,tv[b],P); z.append(s[D.y[q]==0])
    q,c,s=ev(D,fitdet(D,tv,P),R,te,P); return ph,sd,q,c,s,{f:thr(np.concatenate(z),f) for f in FP}
J=[(ph,sd,k,tv,te) for ph,ss in((True,(21,22,23,24,25)),(False,(21,22))) for sd in ss for k,(tv,te) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=sd).split(D.X,D.y,D.g),1)]
O=Parallel(2)(delayed(job)(*j) for j in J)
for ph in(True,False):
    t=pd.DataFrame([dict(target=f,**summ(D,[(q,c,s,t[f]) for p,a,q,c,s,t in O if p==ph and a==sd])) for f in FP for sd in {a for p,a,*_ in O if p==ph}]); g=t.groupby('target')
    print('TEST',od,'physics' if ph else 'NO physics'); print(pd.concat([g.mean(),g.rec.agg(['min','max'])],axis=1).round(4).to_string())
