"Can the training matrix be simplified, and do extra columns help? Deployment schedule is always B, with A every 20 inspections."
from method import *; import time
BASEC=['speed','torque','temp_age','wear','L','M','H','dT','power','strain']; LIM=np.array([11000,12000,13000.])
def cols(D,i,c,L,A,full=False):
    b=(np.column_stack(globals()['full'](D,i,BASE).T) if full else F(D,i,c,L,A,BASE)); d=dict(zip(BASEC,b.T)); m=np.ones((len(i),5),bool) if full else MASK[c]
    z=np.where(m,D.X[i],L); d['air'],d['process']=z[:,0],z[:,1]
    for k,n in enumerate('ABC'): d['ctl'+n]=np.zeros(len(i)) if full else (c==k).astype(float)
    d['strain_ratio']=d['strain']/(D.type[i]@LIM); d['prev_speed'],d['prev_torque']=L[:,2],L[:,3]; d['dT_x_speed']=d['dT']*d['speed']; d['torque_per_speed']=d['torque']/d['speed']; d['age_in_tool']=D.pos[i].astype(float)
    d['is_L_M_H']=D.type[i]@np.array([0,1,2.])
    return d
def matrix(D,tr,kind,R,names):
    X,Y=[],[]; al=np.zeros(len(tr),int)
    def add(C,views,n=1):
        L,A=D.hist(tr,C)
        for v in views:
            c=C[tr] if v=='own' else np.full(len(tr),v if v!='full' else 0); d=cols(D,tr,c,L[tr],A[tr],v=='full'); X.append(np.column_stack([d[k] for k in names])); Y.append(D.y[tr])
    if kind=='16x':
        for C in scheds(D,1): add(C,[0,1,2])
        for _ in range(4): add(R,['full'])
    elif kind=='4x': add(R,[0,1,2,'full'])
    elif kind=='3x': add(R,[0,1,2])
    elif kind=='2x': add(R,['own','full'])
    elif kind=='1x own': add(R,['own'])
    elif kind=='1x full': add(R,['full'])
    return np.vstack(X),np.concatenate(Y)
W=lambda drop=(),add=():[k for k in BASEC if k not in drop]+list(add)
V={'16x base (current)':('16x',W()),'4x base':('4x',W()),'3x base':('3x',W()),'2x base':('2x',W()),'1x own base':('1x own',W()),'1x full base':('1x full',W())}
for k in('16x','1x own'):
    for f in('speed','torque','temp_age','wear','dT','power','strain'): V[f'{k} minus {f}']=(k,W([f]))
    V[f'{k} minus Type']=(k,W('LMH')); V[f'{k} Type as 1 column']=(k,W('LMH',['is_L_M_H'])); V[f'{k} minus temp_age,torque']=(k,W(['temp_age','torque']))
    for n,a in {'air+process':['air','process'],'Control':['ctlA','ctlB','ctlC'],'strain/limit':['strain_ratio'],'prev speed+torque':['prev_speed','prev_torque'],'dT x speed':['dT_x_speed'],'torque/speed':['torque_per_speed'],'inspection no.':['age_in_tool']}.items(): V[f'{k} plus {n}']=(k,W((),a))
    V[f'{k} strain/limit instead of strain+Type']=(k,W(['L','M','H','strain'],['strain_ratio']))
V.update({'2x 8 columns (no temp_age,torque)':('2x',W(['temp_age','torque'])),'1x 8 columns (no temp_age,torque)':('1x own',W(['temp_age','torque'])),'1x 7 columns (strain/limit)':('1x own',W(['L','M','H','strain'],['strain_ratio'])),'2x no physics (air,process)':('2x',W(['dT','power','strain'],['air','process']))})
def fit(D,tr,v,R):
    kind,names=V[v]; X,Y=matrix(D,tr,kind,R,names); return xgb(BASE,X,Y),len(X)
def score(D,m,v,R,idx):
    L,A=D.hist(idx,R); q=idx[D.pos[idx]>0]; d=cols(D,q,R[q],L[q],A[q]); return q,m.score(np.column_stack([d[k] for k in V[v][1]]))
def splits(D,s): return enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=s).split(D.X,D.y,D.g),1)
