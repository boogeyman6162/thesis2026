"Tables + machine-level paired bootstrap. usage: order"
from data import *; import sys,pickle,glob,os
od=sys.argv[1]; D=Data(od); O=sum([pickle.load(open(f,'rb')) for f in sorted(glob.glob(f'final_{od}_*.pkl'))],[])+(pickle.load(open(f'orig_{od}.pkl','rb')) if os.path.exists(f'orig_{od}.pkl') else []); dg=D.d.Diagnostic.values; MD=['Heat Dissipation Failure','Power Failure','Overstrain Failure','Tool Wear Failure']; r=[]; hit={}
NC=np.array([3,2,2])
for v in dict.fromkeys(o[0] for o in O):
    for s in (71,72,73,74,75):
        for of in sorted({o[2] for o in O if o[0]==v}):
            w=[o for o in O if o[0]==v and o[1]==s and o[2]==of]; q=np.concatenate([o[4] for o in w]); x=np.concatenate([o[5] for o in w]); c=np.concatenate([o[6] for o in w]); y=D.y[q]; t=D.det[q]==1
            for f in(.0025,.005,.01,.02):
                a=np.concatenate([o[5]>=o[7][f] for o in w]); r.append(dict(v=v,lim=f*100,s=s,recall=a[t].mean(),all_fail=a[y==1].mean(),FPR=a[y==0].mean(),accuracy=(a==y).mean(),precision=y[a].mean(),AP=average_precision_score(y,x),sensors=(5 if 'ALL' in v else NC[c].mean()),A=(c==0).mean(),C=(c==2).mean(),**{m.split()[0]:a[dg[q]==m].mean() for m in MD}))
                if f==.01: hit.setdefault(v,[]).append(pd.Series(a[t],index=q[t]))
d=pd.DataFrame(r); g=d.groupby(['lim','v'],sort=False).mean().drop(columns='s'); k=[c for c in g if c!='sensors']; g[k]*=100; print('TEST',od); print(g.round(2).to_string())
u=d.groupby(['lim','v','s']).recall.mean().groupby(['lim','v']).agg(['min','max'])*100; print(u.round(1).loc[1.0].to_string())
H={v:pd.concat(h,axis=1).mean(axis=1) for v,h in hit.items()}; P='PROPOSED look-ahead scheduler'; idx=H[P].index; gr=D.g[idx]; G=np.unique(gr); rg=np.random.default_rng(0); I=rg.integers(0,len(G),(10000,len(G))); n=np.array([(gr==z).sum() for z in G]); S=lambda h:np.array([h.loc[idx].values[gr==z].sum() for z in G])
sp=S(H[P]); print('recall@1%% 95%% CI over machines: %.1f [%.1f, %.1f]'%(100*H[P].mean(),*np.percentile(100*sp[I].sum(1)/n[I].sum(1),[2.5,97.5])))
for v in H:
    if v!=P: df=100*(sp-S(H[v]))[I].sum(1)/n[I].sum(1); print('proposed minus %-38s %+5.1f [%.1f, %.1f]'%(v,100*(H[P]-H[v].loc[idx]).mean(),*np.percentile(df,[2.5,97.5])))
