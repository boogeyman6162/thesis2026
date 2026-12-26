"Final choice: Date order, learned scheduler, small matrices (8 detector features, 11 scheduler features). usage: outdir"
import decide as Q,sys; from decide import *
out=sys.argv[1]; D=prep(Data('date')); u=D.d.UDI.values; AB=np.array(list('ABC')); cf=CF['small, 8 columns (no torque,temp_age)']; cap=[]; o=Q.xgb
def spy(P,X,Y,sd=1): cap.append((X,Y)); return o(P,X,Y,sd)
Q.xgb=spy; tr=next(tv for k,(tv,te) in splits(D,51) if 50 in D.g[tv]); n=len(tr); NM=['Speed','Wear','Type_L','Type_M','Type_H','Temp_diff','Power','Torque_x_Wear']
det_(D,tr,cf); X,Y=cap[-1]; d=pd.DataFrame(X,columns=NM).round(2); d.insert(0,'View(info)',np.repeat(['A','B','C','All sensors'],n)); d.insert(0,'Date(info)',np.tile(D.d.Date.values[tr],4)); d.insert(0,'System(info)',np.tile(D.g[tr],4)); d.insert(0,'UDI(info)',np.tile(u[tr],4)); d['TARGET_failure']=Y
assert (d.TARGET_failure.values==np.tile(D.y[tr],4)).all(); d.to_csv(out+'/final_detector_matrix_date.csv',index=False)
sch_(D,tr,cf); X,Y=cap[-1]; I=[]
for a,b in GroupKFold(3).split(tr,groups=D.g[tr]):
    b=tr[b]; C=sset(D,1,8)[0]; i=b[~np.isnan(D.nreq[b])]
    for c in range(3): I.append(pd.DataFrame({'UDI_now(info)':u[i],'UDI_next(info)':u[i+1],'System(info)':D.g[i],'Control_now(info)':AB[C[i]],'nf':D.y[i+1],'sp':D.X[i,2]}))
I=pd.concat(I,ignore_index=True); s=pd.DataFrame(X,columns=NM+['Next_A','Next_B','Next_C']).round(2); m=s.Speed.notna(); assert (s.Speed[m]==I.sp[m]).all() and (Y<=I.nf).all()
s=pd.concat([I.drop(columns=['nf','sp']),s],axis=1); s['TARGET_caught']=Y; s.to_csv(out+'/final_scheduler_matrix_date.csv',index=False)
pd.set_option('display.width',300,'display.max_columns',30); print(len(set(D.g[tr])),d.shape,d.TARGET_failure.sum(),s.shape,Y.sum())
print(d[d['UDI(info)'].isin([4211,4212])].to_string()); print(s[s['UDI_now(info)'].isin([4209,4211,4212])].to_string())
