"More, but still easy, columns for the one-model two-step design; unused splits 121-125. usage: order part nparts"
import simple,confirm; from confirm import *
R=['type','air','process','speed','torque','wear']
V={'4: speed,Temp_diff,Power,TxW (now)':['speed','dT','power','strain'],'6: dataset columns only':R,'7: dataset + Temp_diff':R+['dT'],'8: dataset + Temp_diff,Power':R+['dT','power'],'9: dataset + Temp_diff,Power,TxW':R+['dT','power','strain'],
'7: type,speed,torque,wear + 3 calc':['type','speed','torque','wear','dT','power','strain'],'5: type + 4':['speed','type','dT','power','strain'],'6: speed,torque,wear + 3 calc':['speed','torque','wear','dT','power','strain']}
V={k:v for k,v in V.items() if k[0]=='9'}
if __name__=='__main__':
    od,p,n=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); D=prep(od); O=[]
    for s,k,tv,te in [(s,k,tv,te) for s in(121,122,123,124,125) for k,(tv,te) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=s).split(D.X,D.y,D.g),1)][p::n]:
        inn=[(tv[a],tv[b]) for a,b in StratifiedGroupKFold(4,shuffle=True,random_state=3000+k).split(tv,D.y[tv],D.g[tv])]
        for v,c in V.items():
            m,sh=fit(D,tv,c,True,[Bm,ALL]); g=[(fit(D,a,c,True,[Bm,ALL])[0],b) for a,b in inn]; u=np.quantile(np.concatenate([two(D,mm,b,c,True,1e9,ALL)[1] for mm,b in g]),.9)
            z=np.concatenate([x[D.y[q]==0] for q,x,_ in [two(D,mm,b,c,True,u,ALL) for mm,b in g]]); O.append((v,s,0,k,*two(D,m,te,c,True,u,ALL),{a:thr(z,a) for a in FP},sh))
    pickle.dump(O,open(f'nine_{od}_{p}.pkl','wb'))
