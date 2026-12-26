"9-column training matrix of one fold. usage: outdir"
from simple import *
D=prep('date'); tr,te=next(StratifiedGroupKFold(5,shuffle=True,random_state=101).split(D.X,D.y,D.g)); st=lastT(D,np.random.default_rng(1).random(len(D.X))<.15)
c=['type','air','process','speed','torque','wear','dT','power','strain']; t=pd.DataFrame(np.vstack([feats(D,tr,v,st[tr],c) for v in(Bm,ALL)]),columns=['Type','Air_temp','Process_temp','Speed','Torque','Wear','Temp_diff','Power','Torque_x_Wear']).round(2); t['TARGET_failure']=np.tile(D.det[tr],2)
t.insert(0,'View(info)',np.repeat(['Step 1: speed+torque','Step 2: all 5'],len(tr))); t.insert(0,'UDI(info)',np.tile(D.d.UDI.values[tr],2)); t.to_csv(sys.argv[1]+'/FINAL_9_column_training_matrix.csv',index=False); print(t.shape); print(t[t['UDI(info)'].isin([109,2307,4212,51,161])].to_string())
