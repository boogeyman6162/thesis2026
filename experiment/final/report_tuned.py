from data import *; import sys,pickle,glob
od=sys.argv[1]; D=Data(od); O=sum([pickle.load(open(f,'rb')) for f in sorted(glob.glob(f'tuned_{od}_*.pkl'))],[]); r=[]; H={}; dg=D.d.Diagnostic.values
for v in dict.fromkeys(o[0] for o in O):
    for s in(91,92,93,94,95):
        w=[o for o in O if o[0]==v and o[1]==s]; assert len(w)==5; q,x,c=[np.concatenate([o[j] for o in w]) for j in(4,5,6)]; y=D.y[q]; t=D.det[q]==1
        for f in(.0025,.005,.01,.02):
            a=np.concatenate([o[5]>=o[7][f] for o in w]); r.append(dict(v=v,lim=f*100,s=s,recall=a[t].mean()*100,allf=a[y==1].mean()*100,FPR=a[y==0].mean()*100,acc=(a==y).mean()*100,prec=y[a].mean()*100,AP=average_precision_score(y,x)*100,A=(c==0).mean()*100,C=(c==2).mean()*100,sens=5 if 'ALL' in v else np.array([3,2,2])[c].mean(),**{k[:4]:a[dg[q]==k].mean()*100 for k in('Heat Dissipation Failure','Power Failure','Overstrain Failure','Tool Wear Failure')}))
            H.setdefault((v,f),[]).append(pd.Series(a[t],index=q[t]))
d=pd.DataFrame(r); g=d.groupby(['lim','v'],sort=False); print(od); pd.set_option('display.width',220); print(g.mean().drop(columns='s').join(g.recall.agg(['min','max'])).round(2).to_string())
H={k:pd.concat(h,axis=1).mean(axis=1) for k,h in H.items()}
for f in(.005,.01,.02):
    P=H['5RF TUNED',f]; ix=P.index; gr=D.g[ix]; G=np.unique(gr); I=np.random.default_rng(0).integers(0,len(G),(10000,len(G))); n=np.array([(gr==k).sum() for k in G]); S=lambda h:np.array([h.loc[ix].values[gr==k].sum() for k in G]); print(f,'5RF TUNED CI',np.percentile(100*S(P)[I].sum(1)/n[I].sum(1),[2.5,97.5]).round(1))
    for v in('5RF before tuning','5RF always B','1RF TUNED','5RF ALL SENSORS'): e=100*(S(P)-S(H[v,f]))[I].sum(1)/n[I].sum(1); print('   minus',v,round(100*(P-H[v,f].loc[ix]).mean(),1),np.percentile(e,[2.5,97.5]).round(1))
