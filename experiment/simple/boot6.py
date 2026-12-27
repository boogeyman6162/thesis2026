from data import *; import sys,pickle,glob
D=Data(sys.argv[1]); O=sum([pickle.load(open(f,'rb')) for f in glob.glob(f'six_{sys.argv[1]}_*.pkl')],[]); H={}; MT={'Heat Dissipation Failure','Power Failure','Overstrain Failure'}; dg=D.d.Diagnostic.values
for o in O: q=o[4]; t=D.det[q]==1; H.setdefault(o[0],[]).append(pd.Series((o[5]>=o[7][float(sys.argv[2]) if len(sys.argv)>2 else .01])[t],index=q[t]))
H={v:pd.concat(h).groupby(level=0).mean() for v,h in H.items()}; P=H['6 +type+temp_age']; ix=P.index; gr=D.g[ix]; G=np.unique(gr); I=np.random.default_rng(0).integers(0,len(G),(10000,len(G))); n=np.array([(gr==k).sum() for k in G]); S=lambda h:np.array([h.loc[ix].values[gr==k].sum() for k in G])
print('recall CI',np.percentile(100*S(P)[I].sum(1)/n[I].sum(1),[2.5,97.5]).round(1),'without Tool Wear: %.1f'%(100*P[np.isin(dg[ix],list(MT))].mean()))
for v in H:
    e=100*(S(P)-S(H[v]))[I].sum(1)/n[I].sum(1); print('minus %-50s %+.1f'%(v,100*(P-H[v].loc[ix]).mean()),np.percentile(e,[2.5,97.5]).round(1))
