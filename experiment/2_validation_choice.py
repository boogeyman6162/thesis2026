from scheduler import *; import sys,pickle
D=Data('date'); fs=list(D.folds()); caps=[(8,8),(12,12),(20,20),(30,30),(999,999)]
def job(f,kind):
    k,tr,va,te=f; det=fitdet(D,tr,kind); sch=fitsch(D,tr,kind); o={}
    for a,c in caps:
        for n,C in ((f'rule {a},{c}',refresh(D,a,c)),(f'learned {a},{c}',run(D,sch,va,a,c))):
            q,cc,s=ev(D,det,C,va,1,1); o[n]=(q,cc,s,thr(s[D.y[q]==0]))
    return kind,o
R=Parallel(4)(delayed(job)(f,m) for m in('rf','xgb') for f in fs); pickle.dump(R,open('val2.pkl','wb'))
for m in('rf','xgb'):
    print('VALIDATION detector',m); print((pd.DataFrame({n:summ(D,[o[n] for kk,o in R if kk==m]) for n in R[0][1]}).T).round(3).to_string())
