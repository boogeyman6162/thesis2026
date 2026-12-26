"One-time check on unused splits 111-115: 4/5/6 columns, all-sensor reference, and five model types on the 4 columns. usage: order part nparts"
import simple,confirm; from confirm import *; from sklearn.tree import DecisionTreeClassifier; from sklearn.linear_model import LogisticRegression; from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import make_pipeline; from sklearn.impute import SimpleImputer; from sklearn.preprocessing import StandardScaler
C6=COL['6 physics']; C4=['speed','dT','power','strain']; C5=['speed','type','dT','power','strain']
class W:
    def __init__(s,m): s.m=m
    def fit(s,X,y): s.m.fit(X,y); return s
    def predict(s,X,output_margin=True): p=np.clip(s.m.predict_proba(X)[:,1],1e-6,1-1e-6); return np.log(p/(1-p))+1e-9*0
MD={'XGBoost':lambda:XGBClassifier(**P),'Random Forest':lambda:W(RandomForestClassifier(300,min_samples_leaf=2,n_jobs=1,random_state=1)),'Hist Gradient Boosting':lambda:W(HistGradientBoostingClassifier(max_iter=100,learning_rate=.05,max_depth=4,random_state=1)),'Decision Tree':lambda:W(DecisionTreeClassifier(max_depth=6,min_samples_leaf=5,random_state=1)),'Logistic Regression':lambda:W(make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),LogisticRegression(max_iter=1000)))}
def run(D,s,k,tv,te,inn,nm,c,mk,ps,O):
    simple.XGBClassifier=lambda **_:mk(); m,sh=fit(D,tv,c,True,[Bm,ALL]); g=[(fit(D,a,c,True,[Bm,ALL])[0],b) for a,b in inn]; ab=np.concatenate([two(D,mm,b,c,True,1e9,ALL)[1] for mm,b in g])
    for l,p in ps: u={'B':1e9,'ALL':-1e9}.get(l,np.quantile(ab,1-p)); z=np.concatenate([x[D.y[q]==0] for q,x,_ in [two(D,mm,b,c,True,u,ALL) for mm,b in g]]); O.append((f'{nm} | {l}',s,0,k,*two(D,m,te,c,True,u,ALL),{f:thr(z,f) for f in FP},sh))
if __name__=='__main__':
    od,p,n=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); D=prep(od); O=[]; T=[('two-step',.1)]
    for s,k,tv,te in [(s,k,tv,te) for s in(111,112,113,114,115) for k,(tv,te) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=s).split(D.X,D.y,D.g),1)][p::n]:
        inn=[(tv[a],tv[b]) for a,b in StratifiedGroupKFold(4,shuffle=True,random_state=3000+k).split(tv,D.y[tv],D.g[tv])]
        for nm,c in(('6 columns XGBoost',C6),('5 columns XGBoost',C5)): run(D,s,k,tv,te,inn,nm,c,MD['XGBoost'],T+[('ALL',0)],O)
        for nm,mk in MD.items(): run(D,s,k,tv,te,inn,'4 columns '+nm,C4,mk,T+([('B',0),('ALL',0)] if nm in('XGBoost',) else []),O)
    pickle.dump(O,open(f'f4_{od}_{p}.pkl','wb'))
