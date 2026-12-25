from method import *
D=prep(Data('udi')); P={**BASE}; C=refresh(D,20,999); al=np.arange(len(D.X)); L,A=D.hist(al,C); f=F(D,al,C,L,A,P); g=np.random.default_rng(0); bad=0
for r in g.choice(np.where(D.pos>2)[0],300,replace=False):
    E=Data.__new__(Data); E.__dict__.update(D.__dict__); E.X=np.where(MASK[C],D.X,-9999.); s=np.where(D.g==D.g[r])[0]; fu=s[s>r]; E.X[fu]=g.uniform(0,5000,(len(fu),5)); E.type=D.type.copy(); E.type[fu]=E.type[fu][:,::-1]; prep(E)
    L2,A2=E.hist(s,C); bad+=not np.array_equal(F(E,np.array([r]),C[[r]],L2[[r]],A2[[r]],P),f[[r]],equal_nan=True)
print('leak check changed:',bad,'of 300')
