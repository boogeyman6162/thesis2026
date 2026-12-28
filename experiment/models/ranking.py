"Rank every model by F1 at the 1% alarm limit. Counts are made by hand and checked against scikit-learn. usage: ranking.py A.pkl,B.pkl,... OUT.csv"
import sys,pickle,os,numpy as np,pandas as pd
from sklearn.metrics import recall_score,accuracy_score,precision_score,f1_score,confusion_matrix
R=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','..'); L=.01
a=pd.read_csv(R+'/ai4i2020.csv',encoding='utf-8-sig'); p=pd.read_csv(R+'/AI4I-PMDI.csv',encoding='utf-8-sig')
d=a[['UDI','Machine failure']].merge(p[['UDI','Date','System']],on='UDI',validate='1:1'); d['Date']=pd.to_datetime(d.Date,dayfirst=True); d=d.sort_values(['System','Date','UDI']).reset_index(drop=True)
y=d['Machine failure'].values; g=d.System.values; first=~d.duplicated('System').values; G=np.unique(g); gi=np.searchsorted(G,g)
O={}
for f in sys.argv[1].split(','):
    for o in pickle.load(open(f,'rb')): O.setdefault(o[0],{})[(o[1],o[2])]=o
seeds=sorted({k[0] for k in O['XGBoost']}); T=[]; C={}
for m,v in O.items():
    assert len(v)==5*len(seeds),m; r=[]; c=np.zeros((len(G),3))
    for s in seeds:
        q=np.concatenate([v[s,k][3] for k in range(1,6)]) if (s,1) in v and (s,5) in v else np.concatenate([o[3] for (a_,b_),o in v.items() if a_==s])
        A=np.concatenate([o[6][L] for (a_,b_),o in sorted(v.items()) if a_==s]).astype(int); q=np.concatenate([o[3] for (a_,b_),o in sorted(v.items()) if a_==s]); n=np.concatenate([o[5] for (a_,b_),o in sorted(v.items()) if a_==s])
        assert len(q)==9880 and len(set(q))==9880 and not first[q].any()
        Y=y[q]; TP=((A==1)&(Y==1)).sum(); FP=((A==1)&(Y==0)).sum(); FN=((A==0)&(Y==1)).sum(); TN=((A==0)&(Y==0)).sum(); assert TP+FN==333
        h=[TP/(TP+FN),(TP+TN)/9880,TP/(TP+FP),2*TP/(2*TP+FP+FN)]; k=[recall_score(Y,A),accuracy_score(Y,A),precision_score(Y,A),f1_score(Y,A)]
        assert np.allclose(h,k) and (confusion_matrix(Y,A).ravel()==[TN,FP,FN,TP]).all(); r.append([100*x for x in h]+[TP,FP,n.mean()])
        for j,z in enumerate([(A==1)&(Y==1),(A==1)&(Y==0),(A==0)&(Y==1)]): c[:,j]+=np.bincount(gi[q],z,len(G))
    C[m]=c; T.append([m,*np.mean(r,0),np.std([x[3] for x in r])])
t=pd.DataFrame(T,columns=['Model','Recall','Accuracy','Precision','F1','Caught of 333','Wrong alarms','Average sensors','F1 sd']).sort_values('F1',ascending=False).reset_index(drop=True); t.index+=1
I=np.random.default_rng(0).integers(0,len(G),(10000,len(G))); F=lambda m:(lambda b:200*b[:,0]/(2*b[:,0]+b[:,1]+b[:,2]))(C[m][I].sum(1)); X=F('XGBoost')
t['F1 minus XGBoost (95% CI)']=[f'{t.F1[t.Model==m].iloc[0]-t.F1[t.Model=="XGBoost"].iloc[0]:+.2f} [{np.percentile(F(m)-X,2.5):+.2f}, {np.percentile(F(m)-X,97.5):+.2f}]' for m in t.Model]
pd.set_option('display.width',250,'display.max_columns',30); print('splits',seeds); print(t.round(2).to_string())
if len(sys.argv)>2: t.round(2).to_csv(sys.argv[2],index_label='Rank')
