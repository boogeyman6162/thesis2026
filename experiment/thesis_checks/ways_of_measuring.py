import json,sys,warnings; warnings.filterwarnings('ignore')
nb=json.load(open('master_code/COLAB_SYSTEM_FINAL.ipynb'))
c=[''.join(x['source']) for x in nb['cells'] if x['cell_type']=='code']
def get(k): return [x for x in c if k in x][0]
import re
for k in ['pmdi =','def get_features','def inspect','def find_limits','def add_features','def rf_model']:
    exec(re.sub(r'(?m)^run\(.*$','',get(k)))
from sklearn.ensemble import RandomForestClassifier
what=sys.argv[1]
def plain(): return make_pipeline(SimpleImputer(strategy='median'),RandomForestClassifier(n_estimators=150,min_samples_leaf=5,random_state=1))
def rnd(model,rows,rng):
    last=rows-visit[rows]; cnt=np.where(visit[rows]==0,5,2)
    pick=(rng.random(len(rows))<0.10)&(cnt==2); cnt[pick]=5
    o=pd.Series(np.where(cnt==5,rows,-1)).where(cnt==5)
    last=o.groupby(machine[rows]).ffill(); last=last.where(last.notna(),pd.Series(rows-visit[rows])).astype(int).values
    return get_risk(model,get_features(rows,last)),cnt
def job(seed,fold,tr,te):
    mk=plain if what=='plain' else rf_model
    if what=='random':
        rng=np.random.default_rng([seed,fold])
        kf=StratifiedGroupKFold(4,shuffle=True,random_state=3000+fold)
        nor=[]
        for a,b in kf.split(tr,target[tr],machine[tr]):
            r,_=rnd(train(mk,tr[a]),tr[b],rng); nor.append(r[target[tr[b]]==0])
        nor=np.sort(np.concatenate(nor))[::-1]; l1,l2=np.nan,nor[int(.01*len(nor))]
        risk,cnt=rnd(train(mk,tr),te,rng)
    else:
        l1,l2=find_limits(mk,tr,fold,what if what in('two','all') else 'step'); risk,cnt=inspect(train(mk,tr),te,l1)
    return pd.DataFrame(dict(seed=seed,fold=fold,row=te,fail=target[te],risk=risk,alarm=risk>l2,count=cnt,l1=l1,l2=l2,ntr=len(tr)))
jobs=[delayed(job)(s,f,tr,te) for s in range(121,126) for f,(tr,te) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=s).split(data,target,machine),1)]
d=pd.concat(Parallel(n_jobs=-1 if len(sys.argv)<3 else int(sys.argv[2]))(jobs)); d.to_pickle(what+'.pkl')
print(what,pd.DataFrame([get_score(g) for _,g in d.groupby('seed')]).agg(['mean','std','min','max']).T.round(2).to_string())
if what=='main':
    d['visit']=visit[d.row]; 
    print('follow-up share later',(d[d.visit>0]['count']==5).mean(),'avg excluding first',d[d.visit>0]['count'].mean())
    for k in ['HDF','PWF','OSF','TWF','RNF']:
        g=d[(df[k].values[d.row]==1)&(d.fail==1)]; print(k,len(g)/5,'caught',g.alarm.sum()/5, 'followed',(g['count']==5).mean())
    cause=df[['HDF','PWF','OSF','TWF','RNF']].sum(axis=1).values
    g=d[(d.fail==1)&(cause[d.row]==0)]; print('none',len(g)/5,g.alarm.sum()/5)
    only=(df.TWF==1)&(df[['HDF','PWF','OSF']].sum(axis=1)==0); g=d[only.values[d.row]&(d.fail==1)]; print('only TWF',len(g)/5,g.alarm.sum()/5)
    rule=(df[['HDF','PWF','OSF']].sum(axis=1)>0).values; g=d[rule[d.row]&(d.fail==1)]; print('rule fails',len(g)/5,g.alarm.sum()/5)
    print('failures followed up',(d[d.fail==1]['count']==5).mean(),'missed & not followed',((d.fail==1)&~d.alarm&(d['count']==2)).sum()/5)
    f=d[d.seed==121]
    print(pd.DataFrame({k:get_score(g) for k,g in f.groupby('fold')}).T.round(2).to_string()); print(f.groupby('fold')[['l1','l2','ntr']].first(),f.groupby('fold').size())
    x=pd.DataFrame([get_score(g) for _,g in d.groupby(['seed','fold'])])['Recall (%)']; print('recall 25 tests',x.min(),x.max(),x.std())
    l=d.groupby(['seed','fold'])[['l1','l2']].first(); print(l.describe())
    print(pd.DataFrame({k:get_score(g) for k,g in d.groupby('seed')}).T.round(2).to_string())
    sp,tq,w=df['Rotational speed [rpm]'],df['Torque [Nm]'],df['Tool wear [min]']
    p=tq*sp*2*np.pi/60; h=((df['Process temperature [K]']-df['Air temperature [K]']).round(1)<8.6)&(sp<1380); q=(p<3500)|(p>9000); o=tq*w>df.Type.map({'L':11000,'M':12000,'H':13000}); r=h|q|o
    print('formula rule caught',(r&(target==1)).sum(),'wrong',(r&(target==0)).sum())
    print(df.groupby('Type')['Machine failure'].agg(['size','sum'])); print(pd.DataFrame(data,columns=cols).describe().round(2).to_string()); print(df[['TWF','HDF','PWF','OSF','RNF']].sum(), df[df['Machine failure']==1][['TWF','HDF','PWF','OSF','RNF']].sum(), df.groupby('System').size().describe())
    print(np.corrcoef(data.T).round(2))
