"Scramble every future value, every unmeasured value and all labels: choices and detector inputs must not change."
from method import *
D=prep('date'); tv,te=next(StratifiedGroupKFold(5,shuffle=True,random_state=71).split(D.X,D.y,D.g)); m=fit_scheduler(D,tv); C=run_scheduler(D,te,m); a,w=last_read(D,te,C); r=np.random.default_rng(0); bad=0; T_=r.choice(te[D.pos[te]>2],200,replace=False)
for x in T_:
    E=Data.__new__(Data); E.__dict__.update(D.__dict__); s=np.where(D.g==D.g[x])[0]; E.X=np.where(MASK[C],D.X,-9999.); fu=s[s>x]; E.X[fu]=r.uniform(0,5000,(len(fu),5)); E.type=D.type.copy(); E.type[fu]=np.eye(3)[r.integers(0,3,len(fu))]; inc=E.type@np.array([2,3,5.]); E.cum=pd.Series(inc).groupby(E.g).cumsum().values-inc; E.y=1-D.y; E.det=1-D.det
    C2=run_scheduler(E,s,m); a2,w2=last_read(E,s,C2); i=np.array([x]); p=build(E,i,C2[i],a2[i],w2[i]); q=build(D,i,C[i],a[i],w[i]); bad+=(C2[x]!=C[x]) or not all(np.array_equal(p[k],q[k],equal_nan=True) for k in q)
print('leakage check: changed',bad,'of',len(T_)); print('train/test machines shared:',len(set(D.g[tv])&set(D.g[te])))
