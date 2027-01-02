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

size=np.bincount(machine); end=np.cumsum(size); part=np.minimum(((end-1)*5//len(df)),4)[machine]
splits=[(np.where(part!=i)[0],np.where(part==i)[0]) for i in range(5)]
def bjob(f,tr,te,m):
    def lim(mode):
        ps=np.unique(part[tr]); parts=[(train(rf_model,tr[part[tr]!=p]),tr[part[tr]==p]) for p in ps]
        l1={'two':1,'all':-1}.get(mode)
        if mode=='step': l1=np.quantile(np.concatenate([inspect(q,r,1)[0][visit[r]>0] for q,r in parts]),.9)
        z=np.sort(np.concatenate([inspect(q,r,l1)[0][target[r]==0] for q,r in parts]))[::-1]; return l1,z[int(.01*len(z))]
    l1,l2=lim(m); risk,cnt=inspect(train(rf_model,tr),te,l1)
    return pd.DataFrame(dict(m=m,fail=target[te],alarm=risk>l2,count=cnt,risk=risk))
d=pd.concat(Parallel(n_jobs=-1)(delayed(bjob)(f,tr,te,m) for m in('two','step','all') for f,(tr,te) in enumerate(splits)))
print('block sizes',[len(b) for a,b in splits]); print(pd.DataFrame({k:get_score(g) for k,g in d.groupby('m')}).T.round(2).to_string())
