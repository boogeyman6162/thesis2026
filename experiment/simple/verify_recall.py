"Independent recount: retrain 4/5/6-feature models and count failures by hand under both failure definitions. usage: part|report"
import sys; a0=sys.argv[1]; sys.argv=['x']
from more_features import *; import glob
C={'4':C4,'5':C4+['type'],'6':C4+['type','temp_age']}
if a0!='report':
    D=prep('date'); s=121+int(a0); O=[]
    for k,(tr,te) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=s).split(D.X,D.y,D.g),1):
        assert not set(D.g[tr])&set(D.g[te]); inn=[(tr[a],tr[b]) for a,b in StratifiedGroupKFold(4,shuffle=True,random_state=3000+k).split(tr,D.y[tr],D.g[tr])]
        for v,c in C.items():
            m,_=fit(D,tr,c,True,[Bm,ALL]); g=[(fit(D,a,c,True,[Bm,ALL])[0],b) for a,b in inn]; u=np.quantile(np.concatenate([two(D,mm,b,c,True,1e9,ALL)[1] for mm,b in g]),.9)
            z=np.sort(np.concatenate([x[D.y[q]==0] for q,x,_ in [two(D,mm,b,c,True,u,ALL) for mm,b in g]]))[::-1]; q,x,n=two(D,m,te,c,True,u,ALL)
            for f in(.005,.01): O.append(pd.DataFrame(dict(v=v,s=s,lim=f,UDI=D.d.UDI.values[q],alarm=x>z[int(f*len(z))],n=n)))
    pd.concat(O).to_pickle(f'vr_{s}.pkl')
else:
    a=pd.read_csv('../../ai4i2020.csv',encoding='utf-8-sig').set_index('UDI'); t=pd.concat([pd.read_pickle(f) for f in sorted(glob.glob('vr_*.pkl'))]).join(a[['Machine failure','TWF','HDF','PWF','OSF','RNF']],on='UDI')
    t['rule']=t[['TWF','HDF','PWF','OSF']].max(axis=1); t['mf']=t['Machine failure']
    u=t[(t.v=='4')&(t.s==121)&(t.lim==.01)]; print('rows',len(u),'rule failures',u.rule.sum(),'Machine failure',u.mf.sum(),'in MF not rule',((u.mf==1)&(u.rule==0)).sum(),'in rule not MF',((u.mf==0)&(u.rule==1)).sum())
    for (l,v),g in t.groupby(['lim','v']):
        r=g.groupby('s').apply(lambda h:pd.Series(dict(rule=h.alarm[h.rule==1].mean()*100,mf=h.alarm[h.mf==1].mean()*100,acc_rule=(h.alarm==(h.rule==1)).mean()*100,acc_mf=(h.alarm==(h.mf==1)).mean()*100,caught_rule=h.alarm[h.rule==1].sum(),caught_mf=h.alarm[h.mf==1].sum(),caught_nocause=h.alarm[(h.mf==1)&(h.rule==0)].sum(),sensors=h.n.mean())))
        print(l,v,r.mean().round(2).to_dict(),'per split rule',r['rule'].round(1).tolist())
