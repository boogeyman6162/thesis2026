"Earlier 10/13 and 8/11 designs vs the final design on the same splits 71-75. usage: order"
from data import *; import sys,pickle,glob
od=sys.argv[1]; D=Data(od); P='PROPOSED look-ahead scheduler'; ld=lambda p:sum([pickle.load(open(f,'rb')) for f in sorted(glob.glob(p))],[])
O=[o for o in ld(f'final_{od}_*.pkl') if o[0]==P]+ld(f'simple_{od}_*.pkl')+ld(f'earlier_{od}_*.pkl')+ld(f'orig_{od}.pkl'); r=[]; H={}
for v in dict.fromkeys(o[0] for o in O):
    for s in(71,72,73,74,75):
        w=[o for o in O if o[0]==v and o[1]==s]; assert len(w)==5; q,x,c=[np.concatenate([o[j] for o in w]) for j in(4,5,6)]; assert len(np.unique(q))==len(q); y=D.y[q]; t=D.det[q]==1
        for f in(.005,.01,.02):
            a=np.concatenate([o[5]>=o[7][f] for o in w]); r.append(dict(v=v,lim=f*100,s=s,recall=a[t].mean()*100,FPR=a[y==0].mean()*100,acc=(a==y).mean()*100,prec=y[a].mean()*100,AP=average_precision_score(y,x)*100,sensors=np.array([3,2,2])[c].mean(),B=(c==1).mean()*100))
            if f==.01: H.setdefault(v,[]).append(pd.Series(a[t],index=q[t]))
d=pd.DataFrame(r); g=d.groupby(['lim','v'],sort=False); o=g.mean().drop(columns='s'); z=g.recall.agg(['min','max','std']); print('TEST',od); print(o.join(z).round(2).to_string())
H={v:pd.concat(h,axis=1).mean(axis=1) for v,h in H.items()}; ix=H[P].index; gr=D.g[ix]; G=np.unique(gr); I=np.random.default_rng(0).integers(0,len(G),(10000,len(G))); n=np.array([(gr==k).sum() for k in G]); S=lambda h:np.array([h.loc[ix].values[gr==k].sum() for k in G])
for v in H: b=100*S(H[v])[I].sum(1)/n[I].sum(1); e=100*(S(H[P])-S(H[v]))[I].sum(1)/n[I].sum(1); print('%-44s CI [%.1f, %.1f]  final minus this %+.1f [%.1f, %.1f]'%(v,*np.percentile(b,[2.5,97.5]),100*(H[P]-H[v].loc[ix]).mean(),*np.percentile(e,[2.5,97.5])))
for x in ld(f'earlier_{od}_*.pkl')[:2]: print(x[0],'detector',x[8],'scheduler',x[9])
