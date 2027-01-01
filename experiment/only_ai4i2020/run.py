"""AI4I 2020 only. usage: run.py <design>   tool = tool life found from wear==0 ; rows = plain random rows, no history"""
import json,sys,os
import numpy as np,pandas as pd
from sklearn.model_selection import StratifiedKFold
design=sys.argv[1]
nb=json.load(open('master_code/COLAB_FINAL.ipynb'))
cells=[''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code']
src='\n'.join(cells[1:6]).replace('run("Extra Trees", et_model)','')
from joblib import Parallel,delayed
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler,FunctionTransformer
df=pd.read_csv('ai4i2020.csv',encoding='utf-8-sig')
n=len(df); target=df['Machine failure'].values; any_fail=target
air,process,speed,torque,wear=[df.iloc[:,i].values.astype(float) for i in range(3,8)]
ptype=df.Type.map({'L':0,'M':1,'H':2}).values.astype(float)
minute=df.Type.map({'L':2,'M':3,'H':5})
machine=(wear==0).cumsum()
g=pd.Series(machine); visit=df.groupby(machine).cumcount().values
wear_count=(minute.groupby(machine).cumsum()-minute).values.astype(float)
if design=='tool':
    print('tools',g.nunique(),'counted wear == real wear',(wear_count==wear).mean())
    p=pd.read_csv('AI4I-PMDI.csv').sort_values('UDI')
    print('same groups as PMDI System:',pd.crosstab(machine,p.System.values).gt(0).sum().sum(),'(120 = identical)')
exec(src)
def spl(k,rs,idx):
    if design=='tool': return StratifiedGroupKFold(k,shuffle=True,random_state=rs).split(idx,target[idx],machine[idx])
    return StratifiedKFold(k,shuffle=True,random_state=rs).split(idx,target[idx])
know_wear=design=='rows_wear'
def feats(rows,full):                      # no history: what was not measured is unknown
    X=np.column_stack([ptype,speed,torque,wear,air,process])[rows]
    if not full:
        X[:,4:]=np.nan
        if not know_wear: X[:,3]=np.nan
    return X
def fit(kind,rows):
    if design=='tool':
        if kind=='both': return train(et_model,rows)
        return et_model().fit(get_features(rows,True,train_last[rows]),target[rows])
    if kind=='both': return et_model().fit(np.vstack([feats(rows,False),feats(rows,True)]),np.r_[target[rows],target[rows]])
    return et_model().fit(feats(rows,True),target[rows])
def look(mode,m,rows,lim,rng):
    if design=='tool':
        if mode=='two-step': return inspect(m,rows,lim)
        if mode=='2 sensors': return inspect(m,rows,None)
        rows=np.sort(rows);rows=rows[visit[rows]>0]
        return rows,get_risk(m,get_features(rows,True,rows-visit[rows])),np.full(len(rows),5)
    if mode=='5 sensors': return rows,get_risk(m,feats(rows,True)),np.full(len(rows),5)
    r=get_risk(m,feats(rows,False))
    if mode=='2 sensors' or lim is None: return rows,r,np.full(len(rows),2)
    go=r>lim if mode.startswith('two') else rng.random(len(rows))<lim
    if go.any(): r=np.where(go,get_risk(m,feats(rows,True)),r)
    return rows,r,np.where(go,5,2)
Q={'two-step 10%':.10} if design=='tool' else {'two-step 10%':.10,'two-step 15%':.15,'two-step 20%':.2,'two-step 30%':.3,'random 10%':.1}
MODES=['2 sensors']+list(Q)+['5 sensors']
def job(seed,fold,tr,te):
    inner=[(tr[a],tr[b]) for a,b in spl(4,3000+fold,tr)]
    ms={k:([fit(k,a) for a,b in inner],fit(k,tr)) for k in('both','full')}
    s1=np.concatenate([look('2 sensors',m,b,None,None)[1] for m,(a,b) in zip(ms['both'][0],inner)])
    out=[]
    for mode in MODES:
        rng=np.random.default_rng([seed,fold]);parts,final=ms['full' if mode=='5 sensors' else 'both']
        q=Q.get(mode);lim=None if q is None else q if mode.startswith('random') else np.quantile(s1,1-q)
        key='two-step' if mode.startswith('two') else mode
        nor=[]
        for m,(a,b) in zip(parts,inner):
            r,k,_=look(key,m,b,lim,rng);nor.extend(k[target[r]==0])
        nor=sorted(nor,reverse=True);l2=nor[int(.01*len(nor))]
        r,k,s=look(key,final,te,lim,rng)
        out.append(pd.DataFrame(dict(mode=mode,seed=seed,row=r,y=target[r],alarm=(k>l2)*1,sensor=s)))
    return pd.concat(out)
jobs=[delayed(job)(s,f,tr,te) for s in range(121,126) for f,(tr,te) in enumerate(spl(5,s,np.arange(n)),1)]
d=pd.concat(Parallel(n_jobs=int(sys.argv[2]))(jobs))
def sc(g):
    P=g.y.sum();N=len(g)-P;tp=(g.y*g.alarm).sum();fp=((1-g.y)*g.alarm).sum()
    o=dict(sensors=g.sensor.mean(),recall=100*tp/P,acc=100*(tp+N-fp)/len(g),prec=100*tp/(tp+fp),f1=200*tp/(P+tp+fp),fa=100*fp/N,caught=tp,wrong=fp,scored=len(g),fails=P)
    for c in ['TWF','HDF','PWF','OSF']:
        z=df[c].values[g.row]==1;o[c]=100*g.alarm.values[z].mean()
    return pd.Series(o)
by=d.groupby(['mode','seed']).apply(sc,include_groups=False)
print('\n###',design);print(by.groupby('mode').mean().loc[MODES].round(2).to_string())
print('recall sd over the 5 repeats',by.recall.groupby('mode').std().round(2).to_dict())
