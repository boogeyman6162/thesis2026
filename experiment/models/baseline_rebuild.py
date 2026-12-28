"""The 2020 paper's kind of model rebuilt: bagged trees, the six original columns, all five sensors, a missed failure costs 30 times more.
Tested (a) like the paper, 5 random folds over all 10,000 rows, and (b) on unseen machines, first inspections not scored, as in the thesis. The paper gives no code, so this is an approximation."""
import os,numpy as np,pandas as pd; from joblib import Parallel,delayed
from sklearn.ensemble import BaggingClassifier; from sklearn.tree import DecisionTreeClassifier; from sklearn.model_selection import StratifiedKFold,StratifiedGroupKFold
R=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','..'); a=pd.read_csv(R+'/ai4i2020.csv',encoding='utf-8-sig'); p=pd.read_csv(R+'/AI4I-PMDI.csv',encoding='utf-8-sig')
d=a.merge(p[['UDI','Date','System','Diagnostic']],on='UDI'); d['Date']=pd.to_datetime(d.Date,dayfirst=True); d=d.sort_values(['System','Date','UDI']).reset_index(drop=True)
X=np.column_stack([d.Type.map(dict(L=0,M=1,H=2)),d.iloc[:,[d.columns.get_loc(c) for c in ('Air temperature [K]','Process temperature [K]','Rotational speed [rpm]','Torque [Nm]','Tool wear [min]')]]]).astype(float)
y=d['Machine failure'].values; g=d.System.values; later=d.duplicated('System').values; f=(d.Diagnostic!='No failure').astype(int).values
def one(how,seed,cost,tr,te):
    m=BaggingClassifier(DecisionTreeClassifier(class_weight={0:1,1:cost},random_state=0),100,random_state=seed).fit(X[tr],y[tr]); te=te if how=='random' else te[later[te]]
    return how,seed,cost,te,m.predict_proba(X[te])[:,1]
J=[]
for s in range(121,126):
    for how,k in (('random',StratifiedKFold(5,shuffle=True,random_state=s).split(X,y)),('unseen machines',StratifiedGroupKFold(5,shuffle=True,random_state=s).split(X,f,g))):
        for tr,te in k: J+=[(how,s,c,tr,te) for c in (1,30)]
O=Parallel(4)(delayed(one)(*j) for j in J); T=[]
for how in ('random','unseen machines'):
    for c in (1,30):
        for s in range(121,126):
            q=np.concatenate([o[3] for o in O if o[:3]==(how,s,c)]); v=np.concatenate([o[4] for o in O if o[:3]==(how,s,c)]); t=y[q]==1
            for name,cut in (('majority vote',.5),('false alarms as in the paper (1.25%)',np.sort(v[~t])[::-1][int(.0125*(~t).sum())]),('false alarms as in the thesis (0.88%)',np.sort(v[~t])[::-1][int(.0088*(~t).sum())])):
                h=v>cut; TP,FP,FN=(h&t).sum(),(h&~t).sum(),(~h&t).sum(); T.append([how,c,name,100*TP/(TP+FN),100*(h==t).mean(),100*TP/(TP+FP),200*TP/(2*TP+FP+FN),FP])
print('The alarm limit is set on the test rows themselves, which favours this baseline.'); print(pd.DataFrame(T,columns=['test','cost of a miss','alarm limit','recall','accuracy','precision','F1','wrong']).groupby(['test','cost of a miss','alarm limit']).mean().round(2).to_string())
