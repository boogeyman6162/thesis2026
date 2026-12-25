from scheduler import *
D=Data('date'); k,tr,va,te=next(D.folds()); sch=fitsch(D,tr,'xgb'); C=run(D,sch,te,20,20); L,A=D.hist(te,C); f=F(D,te,C[te],L[te],A[te])
g=np.random.default_rng(0); bad=0
for r in g.choice(te[(D.pos[te]>2)],150,replace=False):
    E=Data.__new__(Data); E.__dict__.update(D.__dict__); E.X=D.X.copy(); s=D.g==D.g[r]; fut=np.where(s&(D.pos>D.pos[r]))[0]
    E.X[fut]=g.uniform(0,5000,(len(fut),5)); E.X[r]=np.where(MASK[C[r]],D.X[r],-9999); past=np.where(s&(D.pos<D.pos[r]))[0]
    for p in past: E.X[p]=np.where(MASK[C[p]],D.X[p],-9999)
    ids=np.where(s)[0]; C2=run(E,sch,ids,20,20); L2,A2=E.hist(ids,C2); bad+=(C2[r]!=C[r]) or not np.array_equal(F(E,np.array([r]),C2[[r]],L2[[r]],A2[[r]]),F(D,np.array([r]),C[[r]],L[[r]],A[[r]]),equal_nan=True)
print('leak check: changed decisions/features after scrambling future + unmeasured values:',bad,'of 150')
