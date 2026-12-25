from method import *; import sys,pickle
od=sys.argv[1]; D=prep(Data(od)); P={**BASE,'full':4}; FP=(.0025,.005,.01,.02); seeds=(21,22,23,24,25)
def job(sd,k,tv,te):
    det=fitdet(D,tv,P); sc=fitsch(D,tv,P); R=refresh(D,20,999); V={'simple rule':R,'learned':run(D,sc,tv,20,999,P)}; T={'simple rule':R,'learned':run(D,sc,te,20,999,P)}
    z={n:[] for n in V}
    for a,b in StratifiedGroupKFold(4,shuffle=True,random_state=3000+k).split(tv,D.y[tv],D.g[tv]):
        d=fitdet(D,tv[a],P)
        for n in V: q,c,s=ev(D,d,V[n],tv[b],P); z[n].append(s[D.y[q]==0])
    o={}
    for n in V: q,c,s=ev(D,det,T[n],te,P); o[n]=(q,c,s,{f:thr(np.concatenate(z[n]),f) for f in FP})
    return sd,k,o
J=[(sd,k,tv,te) for sd in seeds for k,(tv,te) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=sd).split(D.X,D.y,D.g),1)]
R=Parallel(2)(delayed(job)(*j) for j in J); pickle.dump(R,open(f'final2_{od}.pkl','wb'))
for n in('simple rule','learned'):
    t=pd.DataFrame([dict(target=f,split=sd,**summ(D,[(*o[n][:3],o[n][3][f]) for a,k,o in R if a==sd])) for f in FP for sd in seeds]); g=t.groupby('target')
    print('TEST',od,n); print(pd.concat([g[['rec','allrec','fpr','acc','sens']].mean(),g.rec.agg(['min','max'])],axis=1).round(4).to_string())
    m=pd.concat([pd.DataFrame(dict(d=D.d.Diagnostic.values[q],a=s>=t_[.01],b=s>=t_[.02],y=D.y[q])) for _,k,o in R for q,c,s,t_ in [o[n]]]); print(m[m.y==1].groupby('d')[['a','b']].mean().round(3).T.to_string())
