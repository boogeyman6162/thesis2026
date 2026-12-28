"""SHAP and LIME on the measured inputs (whole pipeline), one split. usage: python explain_inputs.py gap|two_diff"""
import os,sys,time,warnings; warnings.filterwarnings("ignore")
kind=sys.argv[1]
here=os.path.dirname(os.path.abspath(__file__))
src=open(os.path.join(here,'two_temps_pairs.py')).read().split('causes = [')[0]
sys.argv=['x',kind]; exec(src)
import shap
from lime.lime_tabular import LimeTabularExplainer
names=["Type","Speed","Torque","Wear"]+(["Gap"] if kind=="gap" else ["Air","Process"])
tr,te=next(StratifiedGroupKFold(5,shuffle=True,random_state=121).split(np.zeros(g["n"]),g["any_fail"],g["machine"]))
m=g["train"](model,tr,False); F=lambda x:m.predict_proba(x)[:,1]
gf=lambda r:g["get_features"](r,True,r)
fail=te[(g["target"][te]==1)&(g["visit"][te]>0)]
rng=np.random.default_rng(0); bg=gf(rng.choice(tr,60,replace=False)); X=gf(fail[::2])
print(kind,"inputs the explainer sees:",X.shape[1],"| values inside the model:",m[:-1].transform(X).shape[1],"| failures explained:",len(X))
t=time.time(); v=shap.Explainer(F,bg,feature_names=names,seed=0)(X)
err=np.abs(v.values.sum(1)+v.base_values-F(X)).max()
print("SHAP mean |value|:",dict(zip(names,np.abs(v.values).mean(0).round(3))),"| sum check error",round(float(err),4),"|",round(time.time()-t),"s")
d=g["df"].iloc[fail[::2]]; h=d.HDF.values==1
print("SHAP heat failures only (%d):"%h.sum(),dict(zip(names,np.abs(v.values[h]).mean(0).round(3))))
t=time.time(); L=LimeTabularExplainer(gf(tr),feature_names=names,class_names=["normal","failure"],discretize_continuous=True,random_state=0)
i=np.where(d.UDI.values==8027)[0]; k=i[0] if len(i) else 0
e=L.explain_instance(X[k],m.predict_proba,num_features=len(names),num_samples=1500)
print("LIME for UDI",d.UDI.values[k],"risk",round(F(X[k:k+1])[0],2),dict((a,round(b,3)) for a,b in e.as_list()),"| fit R2",round(e.score,2),"|",round(time.time()-t),"s")
if kind!="gap": print("correlation Air-Process:",round(np.corrcoef(g["air"],g["process"])[0,1],2))
