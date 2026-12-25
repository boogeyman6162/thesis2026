from scheduler import *; import pickle
D=Data('date'); R=sum([pickle.load(open(f'final_{s}.pkl','rb')) for s in(2026,12)],[])
rows=[]
for f in(.005,.01,.02):
    for sd in(2026,11,12,13,14): rows.append(dict(fpr_target=f,split=sd,**summ(D,[(q,c,s,t[f]) for a,k,q,c,s,t,A in R if a==sd])))
t=pd.DataFrame(rows); print(t.round(4).to_string()); print(t.groupby('fpr_target').agg(['mean','std']).round(4).drop(columns='split',level=0).to_string())
m=[r for r in R if r[0]==2026]; o=pd.concat([pd.DataFrame(dict(i=q,c=c,s=s,a=s>=t[.01],A0=A[:,0],A2=A[:,2],A4=A[:,4])) for _,k,q,c,s,t,A in m]).set_index('i').sort_index()
o['y']=D.y[o.index]; o['req']=D.req[o.index]; o['diag']=D.d.Diagnostic.values[o.index]; o['g']=D.g[o.index]
print(o[o.y==1].groupby('diag').a.agg(['size','sum','mean'])); tn=pd.crosstab(o.y,o.a); print(tn); print('AP',average_precision_score(o.y,o.s),'mix',o.c.value_counts(normalize=True).to_dict())
b=pd.read_pickle('repro_date.pkl').set_index('i').sort_index(); e=o[o.req<3]; b=b.loc[e.index]; g=e.g.values; G=np.unique(g); na=np.array([e.a.values[g==x].sum() for x in G]); nb=np.array([b.a.values[g==x].sum() for x in G]); n=np.array([(g==x).sum() for x in G]); rg=np.random.default_rng(0); I=rg.integers(0,len(G),(20000,len(G))); N=n[I].sum(1); x=na[I].sum(1)/N; y=nb[I].sum(1)/N
print('recall CI',np.percentile(x,[2.5,97.5]),'gain vs reproduced thesis',e.a.mean()-b.a.mean(),np.percentile(x-y,[2.5,97.5]))
