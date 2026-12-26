from data import *; import sys,pickle,glob
D=Data('date'); r=[]; B={}
for f in glob.glob(sys.argv[1]+'_*.pkl'):
    for o in pickle.load(open(f,'rb')): B.setdefault((o[0],o[1]),[]).append(o)
for (v,s),w in B.items():
    q,x,c=[np.concatenate([o[j] for o in w]) for j in(2,3,4)]; y=D.y[q]; t=D.det[q]==1; r.append(dict(v=v,ap=average_precision_score(y,x),A=(c==0).mean(),C=(c==2).mean(),**{f'r{f}':(x>=thr(x[y==0],f))[t].mean() for f in(.0025,.005,.01,.02)}))
g=(pd.DataFrame(r).groupby('v').mean()*100).round(1); g['mean']=g[['r0.005','r0.01','r0.02']].mean(axis=1).round(2); pd.set_option('display.width',200); print(g.sort_values('mean',ascending=False).to_string())
