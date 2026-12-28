# Numbers behind figures/model_kaj_bangla.png (machine 94, seed 121, fold 1). Run from the repo root.
import json,ast,re,io,contextlib
import numpy as np, pandas as pd
g={}
for i,c in enumerate(json.load(open('master_code/COLAB_MAIN_two_step_v2.ipynb'))['cells']):
    if c['cell_type']!='code' or i>10: continue
    s=re.sub(r'^!pip.*$','',c['source'] if isinstance(c['source'],str) else ''.join(c['source']),flags=re.M)
    s=re.sub(r'^run\(.*$','',s,flags=re.M)
    exec(compile(s,'c','exec'),g)
G=type('G',(),g); df=g['df']; n=g['n']; m=g['machine']; t=g['target']; v=g['visit']
row=int(np.where(df.UDI==8027)[0][0]); print('machine',m[row],'visit',v[row])
kf=g['StratifiedGroupKFold'](5,shuffle=True,random_state=121)
for fold,(tr,te) in enumerate(kf.split(np.zeros(n),g['any_fail'],m),1):
    if row in te: break
print('fold',fold,'train rows',len(tr),'train machines',len(set(m[tr])),'test machines',len(set(m[te])),'matrix',2*len(tr))
model=g['train'](g['et_model'],tr,False)
l1,l2=g['find_limits'](g['et_model'],tr,fold,False); print('limits',l1,l2)
rows,risk,sen=g['inspect'](model,te,l1,False)
# reconstruct last temperature row used for each row
o=pd.DataFrame({'row':rows,'m':m[rows],'risk':risk,'sensor':sen,'t':t[rows]})
last=[];cur={}
for r,mm,s in zip(o.row,o.m,o.sensor):
    last.append(cur.get(mm,r-v[r])); 
    if s==5: cur[mm]=r
o['last']=last
x1=g['get_features'](o.row.values,False,o['last'].values); x2=g['get_features'](o.row.values,True,o['last'].values)
o['r1']=g['get_risk'](model,x1); o['r2']=g['get_risk'](model,x2)
for i,c in enumerate(['Type','S','Q','W','D']): o[c]=x1[:,i]; o[c+'2']=x2[:,i]
o['UDI']=df.UDI.values[o.row]; o['diag']=df.Diagnostic.values[o.row]
chk=np.where(o.sensor==5,o.r2,o.r1); print('check',np.abs(chk-o.risk).max())
o['alarm']=o.risk>l2
pd.set_option('display.width',250); pd.set_option('display.max_columns',50)
print(o[o.UDI==8027].T)
k=int(o.index[o.UDI==8027][0]); print(o[o.m==m[row]].loc[k-6:k+6,['UDI','Type','S','Q','W','D','W2','D2','r1','r2','sensor','alarm','t','diag']].round(3))
et=model[-1]; X=model[:-1].transform(x2[[k]]); p=np.array([e.predict_proba(X)[0,1] for e in et.estimators_]); print('trees>0.5 step2',(p>.5).sum(),p.mean(),[round(z,2) for z in p[:12]])
X=model[:-1].transform(x1[[k]]); p=np.array([e.predict_proba(X)[0,1] for e in et.estimators_]); print('trees step1',(p>.5).sum(),p.mean())
print('names',model[1].get_feature_names_out(['Type','Speed','Torque','Wear','Gap']))
print('counts: 2-sensor',(o.sensor==2).sum(),'5',(o.sensor==5).sum(),'alarm',o.alarm.sum(),'alarm&fail',(o.alarm&(o.t==1)).sum(),'fail',o.t.sum())
print(o[(o.sensor==5)&~o.alarm&(o.t==0)&(o.r1<.4)][['UDI','m','Type','S','Q','W','D','W2','D2','r1','r2','diag']].round(3).head(12))
print(o[(o.sensor==5)&(o.r1<=l2)&o.alarm][['UDI','m','Type','S','Q','W','D','W2','D2','r1','r2','diag']].round(3).head(12))
print(o[(o.sensor==2)&o.alarm].shape, 'l1<l2',l1<l2)
q=o[o.UDI.isin([8026,8028])]; print(q[['UDI','Type','S','Q','W','D','W2','D2','r1','r2','sensor','alarm','t']])
for u in (8026,8027,8028):
    j=int(o.index[o.UDI==u][0])
    for nm,x in (('s1',x1),('s2',x2)):
        X=model[:-1].transform(x[[j]]); p=np.array([e.predict_proba(X)[0,1] for e in et.estimators_]); print(u,nm,'>.5:',(p>.5).sum(),'mean',round(p.mean(),4), 'TorqueWear',X[0,12])
print('test normals wrong alarms',(o.alarm&(o.t==0)).sum(),'of',(o.t==0).sum())
