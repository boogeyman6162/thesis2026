"4/5/6/9/10+13 features next to Matzka 2020; same splits 121-125, Date order. usage: (none)"
from data import *; import pickle,glob
ld=lambda p:sum([pickle.load(open(f,'rb')) for f in sorted(glob.glob(p))],[])
D=Data('date'); mf=pd.read_csv('../../ai4i2020.csv',encoding='utf-8-sig').set_index('UDI')['Machine failure'].loc[D.d.UDI.values].values
N=ld('late_date_*.pkl') or ld('../v2/late_date_*.pkl'); N=[(o[0],o[1],o[2],o[3],o[4],o[5],np.array([3,2,2])[o[6]],o[7]) for o in N]
O=ld('six_date_*.pkl')+ld('nine_date_*.pkl')+N; r=[]
for v in dict.fromkeys(o[0] for o in O):
    for f in(.005,.01):
        for s in range(121,126):
            w=[o for o in O if o[0]==v and o[1]==s]; assert len(w)==5; q,n=[np.concatenate([o[j] for o in w]) for j in(4,6)]; assert len(np.unique(q))==len(q)==9880
            a=np.concatenate([o[5]>=o[7][f] for o in w]); y=mf[q]==1; t=D.det[q]==1
            r.append(dict(v=v,lim=f*100,sensors=n.mean(),recall2020=a[y].mean()*100,acc2020=(a==y).mean()*100,FPR2020=a[~y].mean()*100,prec2020=y[a].mean()*100,caught=(a&y).sum(),failures=y.sum(),false_alarms=(a&~y).sum(),recall_rule=a[t].mean()*100,acc_rule=(a==(D.y[q]==1)).mean()*100,FPR_rule=a[D.y[q]==0].mean()*100))
print(pd.DataFrame(r).groupby(['lim','v'],sort=False).mean().round(2).to_string())
print('Matzka 2020 (published confusion matrix, 10,000 rows): recall 86.73 acc 98.34 FPR 1.25 prec 70.84 caught 294/339 false alarms 121, 5 sensors')
