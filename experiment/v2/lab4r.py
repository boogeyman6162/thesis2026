from lab2 import *; import glob; od=sys.argv[1]; D=prep(Data('date' if od=='L5' else od)); O=sum([pickle.load(open(f,'rb')) for f in sorted(glob.glob(f'lab4_{od}_*.pkl'))],[]); r=[]
for v in dict.fromkeys(o[0] for o in O):
    for s in sorted({o[1] for o in O}):
        for of in sorted({o[2] for o in O if o[0]==v}):
            w=[o for o in O if o[0]==v and o[1]==s and o[2]==of]; q,x,c=[np.concatenate([o[j] for o in w]) for j in(3,4,5)]; y=D.y[q]; t=D.det[q]==1; al=x>=thr(x[y==0]); dg=D.d.Diagnostic.values[q]
            r.append(dict(v=v,A=(c==0).mean(),C=(c==2).mean(),ap=average_precision_score(y,x),**{f'r{f}':(x>=thr(x[y==0],f))[t].mean() for f in(.0025,.005,.01,.02)},**{k[:4]:al[dg==k].mean() for k in MODES}))
d=pd.DataFrame(r); print((d.groupby('v',sort=False).mean()*100).round(1).to_string()); print('sd over splits x offsets at 1%:',(d.groupby('v')['r0.01'].std()*100).round(2).to_dict())
