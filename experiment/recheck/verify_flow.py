"""Independent row-by-row replay of the 6-feature two-step rule. Only training and limits come from the master code;
features and the decision flow are rewritten in plain Python. usage: verify_flow.py SEED OUT.csv"""
import sys,os; seed=int(sys.argv[1]); R=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','..')
exec(open(R+'/master_code/master_6_features.py').read().split('# 8. TEST ON UNSEEN MACHINES')[0].replace('FOLDER = "."','FOLDER = %r'%R))
import math; rec=data.to_dict('records'); W={'L':2,'M':3,'H':5}; C={'L':0,'M':1,'H':2}; out=[]
for fold,(tr,te) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=seed).split(np.zeros(N),any_failure,machine),1):
    m=train_model(tr); sus,alm=learn_limits(tr,fold); f=lambda x:float(m.predict(np.array([x],float),output_margin=True)[0])
    by={}
    for i in te: by.setdefault(rec[i]['System'],[]).append(rec[i])
    for sysid,rows in by.items():
        temp=None; age=0; count=0
        for j,r in enumerate(rows):
            P=r['Torque']*r['Speed']*2*math.pi/60
            if j==0: temp=r['Process']-r['Air']; age=0; count+=W[r['Type']]; continue
            age+=1; s1=f([r['Speed'],temp,P,r['Torque']*count,C[r['Type']],age]); n=2; s2=None
            if s1<sus: ans='Normal'
            else:
                temp=r['Process']-r['Air']; age=0; n=5; s2=f([r['Speed'],temp,P,r['Torque']*r['Wear'],C[r['Type']],0]); ans='Failure' if s2>alm else 'Normal'
            count+=W[r['Type']]; out.append((seed,fold,r['UDI'],s1,s2,n,ans,r['Failure2020'],alm>sus,s1>alm))
pd.DataFrame(out,columns='seed fold UDI s1 s2 sensors answer true alarm_above_suspicion s1_above_alarm'.split()).to_csv(sys.argv[2],index=False)
