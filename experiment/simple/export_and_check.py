"Training matrix of one fold + leakage check. usage: outdir"
import confirm; from confirm import *
D=prep('date'); tr,te=next(StratifiedGroupKFold(5,shuffle=True,random_state=101).split(D.X,D.y,D.g)); c=COL['6 physics']; m,_=fit(D,tr,c,True,[Bm,ALL])
st=lastT(D,np.random.default_rng(1).random(len(D.X))<.15); X=np.vstack([feats(D,tr,v,st[tr],c) for v in(Bm,ALL)])
t=pd.DataFrame(X,columns=['Speed','Wear','Type','Temp_diff','Power','Torque_x_Wear']).round(2); t['TARGET_failure']=np.tile(D.det[tr],2); t.insert(0,'View(info)',np.repeat(['Step 1: speed+torque','Step 2: all 5'],len(tr))); t.insert(0,'UDI(info)',np.tile(D.d.UDI.values[tr],2)); t.to_csv(sys.argv[1]+'/SIMPLE_training_matrix.csv',index=False)
print(t.shape,t.TARGET_failure.sum(),'missing',t.isna().sum().to_dict()); u=t[t.TARGET_failure==1]['UDI(info)'].unique()[[0,4,9]]; print(t[t['UDI(info)'].isin([*u,tr[50]+1])].sort_values('UDI(info)').to_string())
q,x,n=two(D,m,te,c,True,None or np.quantile(two(D,m,tr,c,True,1e9,ALL)[1],.9),ALL); cut=np.quantile(two(D,m,tr,c,True,1e9,ALL)[1],.9)
import copy; E_=copy.copy(D); E_.X=D.X.copy(); r=np.random.default_rng(0); k=q[n==2]; E_.X[k[:,None],[0,1,4]]=r.uniform(0,5000,(len(k),3)); E_.y=1-D.y; E_.det=1-D.det; q2,x2,n2=two(E_,m,te,c,True,cut,ALL); print('unmeasured values and labels scrambled -> changed scores:',(x!=x2).sum(),'of',len(q),'| machines shared:',len(set(D.g[tr])&set(D.g[te])))
bad=0
for z in r.choice(q,150,replace=False):
    F=copy.copy(D); F.X=D.X.copy(); fu=np.where((D.g==D.g[z])&(np.arange(len(D.X))>z))[0]; F.X[fu]=r.uniform(0,5000,(len(fu),5)); g=np.where(D.g==D.g[z])[0]; a,b,_=two(F,m,g,c,True,cut,ALL); bad+=b[a==z][0]!=x[q==z][0]
print('future scrambled -> changed:',bad,'of 150')
