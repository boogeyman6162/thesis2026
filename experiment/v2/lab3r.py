from lab2 import *; D=prep(Data('date')); O=sum([pickle.load(open(f'lab3_{p}.pkl','rb')) for p in range(4)],[]); r=[]
for v in dict.fromkeys(o[0] for o in O):
    for s in(61,62,63):
        w=[o for o in O if o[0]==v and o[1]==s]; q,x,c=[np.concatenate([o[j] for o in w]) for j in(2,3,4)]; y=D.y[q]; t=D.det[q]==1; r.append(dict(v=v,A=(c==0).mean(),C=(c==2).mean(),ap=average_precision_score(y,x),**{f'r{f}':(x>=thr(x[y==0],f))[t].mean() for f in(.0025,.005,.01,.02)}))
print((pd.DataFrame(r).groupby('v',sort=False).mean()*100).round(1).to_string())
