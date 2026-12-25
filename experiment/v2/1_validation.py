from method import *; import sys
D=prep(Data(sys.argv[1])); fs=list(D.folds())
cfg={'base':{},'full4':dict(full=4),'mono':dict(mono=True),'full4+mono':dict(full=4,mono=True),'full8+mono+d3':dict(full=8,mono=True,depth=3,ntree=500)}; caps=[(20,999),(40,999)]
def job(n,f):
    P={**BASE,**cfg[n]}; k,tr,va,te=f; det=fitdet(D,tr,P); o={}; sc=fitsch(D,tr,P) if n in('full4+mono',) else None
    for a,c in caps:
        for m,C in [(f'rule {a},{c}',refresh(D,a,c))]+([(f'learned {a},{c}',run(D,sc,va,a,c,P))] if sc else []): q,cc,s=ev(D,det,C,va,P); o[m]=(q,cc,s,s[D.y[q]==0])
    return n,o
R=Parallel(2)(delayed(job)(n,f) for n in cfg for f in fs); t={}
for n in cfg:
    O=[o for a,o in R if a==n]
    for m in O[0]: t[n+' | '+m]={f'{k}@{f}':summ(D,[(q,c,s,thr(z,f)) for q,c,s,z in (o[m] for o in O)])[k] for f in(.001,.002,.005,.01,.02) for k in('rec','acc')}
print('VALIDATION',sys.argv[1]); print((pd.DataFrame(t).T*100).round(1).to_string())
