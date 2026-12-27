"""Final recheck of the 5- or 6-feature two-step design with every baseline in ONE harness.
Uses the functions of master_code/master_{5,6}_features.py (sections 1-7). Label for scoring: AI4I 2020 'Machine failure'.
usage: python recheck.py SEED GROUP(main|models|leak) OUT.pkl [5|6]"""
import sys,os,pickle; seed,grp,out=int(sys.argv[1]),sys.argv[2],sys.argv[3]; NF=sys.argv[4] if len(sys.argv)>4 else '5'
R=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','..')
src=open(R+'/master_code/master_%s_features.py'%NF).read().split('# 8. TEST ON UNSEEN MACHINES')[0].replace('FOLDER = "."','FOLDER = %r'%R); exec(src)
from sklearn.ensemble import RandomForestClassifier,HistGradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
LIMS=(.005,.01,.02)
XGB=lambda:XGBClassifier(n_estimators=100,max_depth=4,learning_rate=.05,min_child_weight=2,subsample=.8,colsample_bytree=.8,n_jobs=1,random_state=1)
MOD={'Random Forest':lambda:RandomForestClassifier(200,min_samples_leaf=2,n_jobs=1,random_state=1),'Hist Gradient Boosting':lambda:HistGradientBoostingClassifier(max_iter=100,learning_rate=.05,random_state=1),
 'Decision Tree':lambda:DecisionTreeClassifier(max_depth=6,min_samples_leaf=5,random_state=1),'Logistic Regression':lambda:make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),LogisticRegression(max_iter=1000))}
LIMIT=np.array([11000,12000,13000.])[type_code.astype(int)]
def score_of(m,X):
    if isinstance(m,XGBClassifier): return m.predict(X,output_margin=True)
    p=np.clip(m.predict_proba(X)[:,1],1e-9,1-1e-9); return np.log(p/(1-p))+1e-9*np.arange(len(X))/max(len(X),1)
def ctl_features(rows,c,last):               # c: 0=A(air,process,speed) 1=B(speed,torque) 2=C(torque,wear)
    known,l=last>=0,np.maximum(last,0); old=np.where(known,process[l]-air[l],np.nan)
    dT=np.where(c==0,process[rows]-air[rows],old); sp=np.where(c==2,np.nan,speed[rows]); tq=np.where(c==0,np.nan,torque[rows]); w=np.where(c==2,wear[rows],wear_counted[rows])
    t={'Speed':sp,'Temp_diff':dT,'Power':tq*sp*2*np.pi/60,'Torque_x_Wear':tq*w,'Type':type_code[rows],'Temp_age':np.where(c==0,0.,np.where(known,rows-l,np.nan))}; return np.column_stack([t[f] for f in FEATURES])
def train(rows,mk,views='both'):
    L=TRAIN_LAST[rows]
    if views=='both': X=[make_features(rows,False,L),make_features(rows,True,L)]
    if views=='all': X=[make_features(rows,True,L)]
    if views=='abc': X=[ctl_features(rows,np.full(len(rows),c),L) for c in(0,1,2)]
    return mk().fit(np.vstack(X),np.tile(target[rows],len(X)))
def run(m,rows,policy,cut=None):
    score=np.full(N,np.nan); n=np.full(N,5); lt={}; rnd=np.random.default_rng(5).random(N)<SUSPICIOUS_SHARE
    for t in range(position[rows].max()+1):
        now=rows[position[rows]==t]
        if t==0: lt=dict(zip(machine[now],now)); continue
        last=np.array([lt[g] for g in machine[now]])
        if policy=='all5': score[now]=score_of(m,make_features(now,True,last)); continue
        if policy=='rotate':
            c=np.full(len(now),(t-1)%3); score[now]=score_of(m,ctl_features(now,c,last)); n[now]=np.array([3,2,2])[c]
            for r in now[c==0]: lt[machine[r]]=r
            continue
        s=score_of(m,make_features(now,False,last)); n[now]=2
        again={'two':s>=(cut if cut is not None else np.inf),'B':np.zeros(len(now),bool),'random':rnd[now]}[policy]
        if again.any():
            s[again]=score_of(m,make_features(now[again],True,last[again])); n[now[again]]=5
            for r in now[again]: lt[machine[r]]=r
        score[now]=s
    q=rows[position[rows]>0]; return q,score[q],n[q]
def rules(rows,mode):                        # published AI4I label rules, no learning
    al=np.zeros(N,bool); n=np.full(N,5); lt={}
    for t in range(position[rows].max()+1):
        now=rows[position[rows]==t]
        if t==0: lt=dict(zip(machine[now],now)); continue
        last=np.array([lt[g] for g in machine[now]]); P=torque[now]*speed[now]*2*np.pi/60; pw=(P<3500)|(P>9000); true=(process-air)[now]; old=(process-air)[last]
        exact=pw|((true<8.6)&(speed[now]<1380))|(torque[now]*wear[now]>LIMIT[now])
        if mode=='all5': al[now]=exact; continue
        est=torque[now]*wear_counted[now]; step1=pw|((old<8.6)&(speed[now]<1380))|(est>LIMIT[now])
        if mode=='B': al[now]=step1; n[now]=2; continue
        again=~pw&(((speed[now]<1380)&(old<10))|((est>.93*LIMIT[now])&(est<1.07*LIMIT[now]))); al[now]=np.where(again,exact,step1); n[now]=np.where(again,5,2)
        for r in now[again]: lt[machine[r]]=r
    q=rows[position[rows]>0]; return q,al[q].astype(float),n[q]
O=[]
for fold,(tr,te) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=seed).split(np.zeros(N),any_failure,machine),1):
    assert not set(machine[tr])&set(machine[te]); inn=[(tr[i],tr[j]) for i,j in StratifiedGroupKFold(4,shuffle=True,random_state=3000+fold).split(tr,any_failure[tr],machine[tr])]
    def thr(parts):
        z=np.sort(np.concatenate([s[any_failure[q]==0] for q,s,_ in parts]))[::-1]; return {f:z[int(f*len(z))] for f in LIMS}
    def add(name,mk,views,policy):
        m=train(tr,mk,views); g=[(train(i,mk,views),j) for i,j in inn]; cut=None
        if policy=='two': cut=np.quantile(np.concatenate([run(a,b,'B')[1] for a,b in g]),1-SUSPICIOUS_SHARE)
        th=thr([run(a,b,policy,cut) for a,b in g]); q,s,n=run(m,te,policy,cut); O.append((name,seed,fold,q,{f:s>th[f] for f in LIMS},n)); return m,cut,q,s
    if grp=='main':
        add('PROPOSED two-step XGBoost',XGB,'both','two'); add('All 5 sensors always',XGB,'all','all5'); add('Only speed+torque (B)',XGB,'both','B'); add('Random 10% follow-up',XGB,'both','random'); add('Rotate A/B/C',XGB,'abc','rotate')
        for nm,md in(('Published rules, all 5 sensors','all5'),('Published rules, two-step','two'),('Published rules, B only','B')): q,a,n=rules(te,md); O.append((nm,seed,fold,q,{f:a>0 for f in LIMS},n))
    if grp=='models':
        for nm,mk in MOD.items(): add('Two-step '+nm,mk,'both','two')
    if grp=='leak' and fold==1:
        m,cut,q,s=add('x',XGB,'both','two'); _,s0,n0=run(m,te,'two',cut); keep=(air.copy(),process.copy(),wear.copy(),target.copy(),failure_2020.copy(),any_failure.copy()); rng=np.random.default_rng(0)
        hid=q[n0==2]; first=te[position[te]==0]
        for v in(air,process,wear): v[hid]=rng.permutation(v[hid])+rng.normal(0,50,len(hid))
        for v in(target,failure_2020,any_failure): v[te]=rng.permutation(v[te])
        s1=run(m,te,'two',cut)[1]; print('scores changed after scrambling unmeasured sensors and all test labels:',int((s0!=s1).sum()),'of',len(s0))
        for v,k in zip((air,process,wear,target,failure_2020,any_failure),keep): v[:]=k
        late=te[position[te]>40]; bk=[v.copy() for v in(air,process,speed,torque,wear)]
        for v in(air,process,speed,torque,wear): v[late]=rng.permutation(v[late])
        s2=run(m,te,'two',cut)[1]; e=position[q]<=40; print('scores up to inspection 40 changed after scrambling the future:',int((s0[e]!=s2[e]).sum()),'of',int(e.sum())); print('later scores changed (should be many):',int((s0[~e]!=s2[~e]).sum()),'of',int((~e).sum()))
pickle.dump((O,failure_2020,machine,data.Diagnostic.values),open(out,'wb'))
