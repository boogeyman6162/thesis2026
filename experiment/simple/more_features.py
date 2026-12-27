"Do extra easy columns help? usage: order part nparts seeds out names(or all)"
import simple,confirm; from confirm import *
base=simple.feats; DT={}
def feats2(D,i,mask,st,cols,hist=True):
    m=np.broadcast_to(mask,(len(i),5)); st=np.asarray(st); own=[c for c in cols if c in KN]; d=dict(zip(own,base(D,i,mask,st,own,hist).T)); k=st>=0; j=np.maximum(st,0)
    if 'temp_age' in cols: d['temp_age']=np.where(m[:,0],0.,np.where(k,i-j,np.nan))
    if 'step' in cols: d['step']=m.sum(1).astype(float)
    if 'insp_no' in cols: d['insp_no']=D.pos[i].astype(float)
    if 'gap_days' in cols: d['gap_days']=D.gap[i]
    if 'torque_per_speed' in cols: b=base(D,i,mask,st,['torque','speed'],hist); d['torque_per_speed']=b[:,0]/b[:,1]*1000
    if 'dT_change' in cols: b=base(D,i,mask,st,['dT'],hist)[:,0]; d['dT_change']=np.where(m[:,0]&k,b-(D.X[j,1]-D.X[j,0]),0.)
    if 'prev_speed' in cols: p=np.maximum(i-1,0); o=D.pos[i]>0; d['prev_speed']=np.where(o,D.X[p,2],np.nan); d['prev_torque']=np.where(o,D.X[p,3],np.nan)
    return np.column_stack([d[c] for c in cols])
KN={'air','process','speed','torque','wear','L','M','H','type','dT','power','strain'}; simple.feats=feats2
C4=['speed','dT','power','strain']; V={'4 (now)':C4,'5 +type':C4+['type'],'5 +torque':C4+['torque'],'5 +wear':C4+['wear'],'6 +type+wear':C4+['type','wear'],'6 +type+torque':C4+['type','torque'],'7 +torque+wear+type':C4+['torque','wear','type'],'9 +air+process too':C4+['torque','wear','type','air','process'],'5 +temp_age':C4+['temp_age'],'6 +type+temp_age':C4+['type','temp_age'],'5 +step (2 or 5 sensors)':C4+['step'],'6 +type+step':C4+['type','step'],'5 +inspection no':C4+['insp_no'],'5 +days since last':C4+['gap_days'],'5 +torque/speed':C4+['torque_per_speed'],'5 +dT change':C4+['dT_change'],'6 +previous speed,torque':C4+['prev_speed','prev_torque'],'8 +torque,wear,type,temp_age':C4+['torque','wear','type','temp_age']}
if __name__=='__main__':
    od,p,n=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); D=prep(od); O=[]; W=V if sys.argv[6]=='all' else {k:V[k] for k in sys.argv[6].split('|')}
    t=pd.to_datetime(D.d.Date,dayfirst=True); g_=(t-t.shift()).dt.total_seconds().values/86400; D.gap=np.where(D.pos>0,g_,np.nan)
    for s,k,tv,te in [(s,k,tv,te) for s in eval(sys.argv[4]) for k,(tv,te) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=s).split(D.X,D.y,D.g),1)][p::n]:
        inn=[(tv[a],tv[b]) for a,b in StratifiedGroupKFold(4,shuffle=True,random_state=3000+k).split(tv,D.y[tv],D.g[tv])]
        for v,c in W.items():
            m,sh=fit(D,tv,c,True,[Bm,ALL]); g=[(fit(D,a,c,True,[Bm,ALL])[0],b) for a,b in inn]; u=np.quantile(np.concatenate([two(D,mm,b,c,True,1e9,ALL)[1] for mm,b in g]),.9)
            z=np.concatenate([x[D.y[q]==0] for q,x,_ in [two(D,mm,b,c,True,u,ALL) for mm,b in g]]); O.append((v,s,0,k,*two(D,m,te,c,True,u,ALL),{f:thr(z,f) for f in FP},sh))
    pickle.dump(O,open(f'{sys.argv[5]}_{od}_{p}.pkl','wb'))
