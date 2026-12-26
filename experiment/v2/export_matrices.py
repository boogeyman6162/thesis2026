"Write the detector and learned-scheduler training matrices of one training fold as CSV. usage: outdir"
from simplify import *; import method as M,sys
out=sys.argv[1]; D=prep(Data('udi')); R=refresh(D,20,999); u=D.d.UDI.values; v='2x 8 columns (no temp_age,torque)'
tr=next(tv for k,(tv,te) in splits(D,41) if 50 in D.g[tv]); n=len(tr); AB=np.array(list('ABC'))
X,Y=matrix(D,tr,'2x',R,V[v][1]); d=pd.DataFrame(X,columns=['Speed','Wear','Type_L','Type_M','Type_H','Temp_diff','Power','Torque_x_Wear']).round(2)
d.insert(0,'View(info)',np.r_[AB[R[tr]],['All sensors']*n]); d.insert(0,'System(info)',np.tile(D.g[tr],2)); d.insert(0,'UDI(info)',np.tile(u[tr],2)); d['TARGET_failure']=Y; d.to_csv(out+'/detector_training_matrix.csv',index=False)
cap=[]; o=M.xgb
def spy(P,X,Y,sd=1): cap.append((X,Y)); return o(P,X,Y,sd)
M.xgb=spy; M.fitsch(D,tr,{**BASE,'full':4}); X,Y=cap[-1]; info=[]
for a,b in GroupKFold(3).split(tr,groups=D.g[tr]):
    b=tr[b]
    for C in scheds(D,8):
        i=b[~np.isnan(D.nreq[b])]
        for c in range(3): info.append(pd.DataFrame({'UDI_now(info)':u[i],'UDI_next(info)':u[i+1],'System(info)':D.g[i],'Control_now(info)':AB[C[i]],'nf':D.y[i+1],'sp':D.X[i,2]}))
I=pd.concat(info,ignore_index=True); s=pd.DataFrame(X,columns=['Speed','Torque','Temp_age','Wear','Type_L','Type_M','Type_H','Temp_diff','Power','Torque_x_Wear','Next_A','Next_B','Next_C']).round(2)
assert len(I)==len(s); m=s.Speed.notna(); assert (s.Speed[m]==I.sp[m]).all() and (Y<=I.nf).all()
s=pd.concat([I.drop(columns=['nf','sp']),s],axis=1); s['TARGET_caught']=Y; s.to_csv(out+'/scheduler_training_matrix.csv',index=False)
pd.set_option('display.width',300,'display.max_columns',30)
print(len(set(D.g[tr])),'systems',n,'rows',D.y[tr].sum(),'fail'); print(d.shape,Y.sum(),d.TARGET_failure.sum()); print(d[d['UDI(info)'].isin([4211,4212,4213])].to_string())
print(s.shape); q=s[s['UDI_now(info)'].isin([4210,4211])]; print(q.drop_duplicates().to_string())
