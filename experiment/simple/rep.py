from data import *; import sys,pickle,glob
D=Data(sys.argv[2]); O=sum([pickle.load(open(f,'rb')) for f in glob.glob(f'{sys.argv[1]}_{sys.argv[2]}_*.pkl')],[]); O=list({(o[0],o[1],o[3]):o for o in reversed(O)}.values()); r=[]; dg=D.d.Diagnostic.values
for v in dict.fromkeys(o[0] for o in O):
    for s in sorted({o[1] for o in O}):
        w=[o for o in O if o[0]==v and o[1]==s]; assert len(w)==5; q,x,n=[np.concatenate([o[j] for o in w]) for j in(4,5,6)]; y=D.y[q]; t=D.det[q]==1
        for f in(.005,.01,.02): a=np.concatenate([o[5]>=o[7][f] for o in w]); r.append(dict(v=v,lim=f*100,recall=a[t].mean()*100,FPR=a[y==0].mean()*100,acc=(a==y).mean()*100,sensors=n.mean(),follow=(n>2).mean()*100,**{k[:4]:a[dg[q]==k].mean()*100 for k in('Heat Dissipation Failure','Power Failure','Overstrain Failure','Tool Wear Failure')},rows=w[0][8][0],cols=w[0][8][1]))
d=pd.DataFrame(r); g=d.groupby(['lim','v'],sort=False); pd.set_option('display.width',250,'display.max_colwidth',80); print(g.mean().join(g.recall.agg(['min','max'])).round(2).to_string())
