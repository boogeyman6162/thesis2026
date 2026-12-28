"""Two-step sensing with the six ORIGINAL AI4I 2020 columns (Type, Air, Process, Speed, Torque, Wear), no computed physics features.
Step 1: speed and torque are new, the temperatures are the last measured ones, wear is counted. usage: raw_features.py OUT.pkl JOBS"""
import sys,os,pickle,multiprocessing as mp_
H=os.path.dirname(os.path.abspath(__file__)); g={'__name__':'m','__file__':H+'/models.py'}; exec(open(H+'/models.py').read(),g); np=g['np']; mine=g['make_features']; XY0=g['XY']
def raw(rows,full,last):
    k=last>=0; l=np.maximum(last,0)
    if full: A,P,W=g['air'][rows],g['process'][rows],g['wear'][rows]
    else: A,P,W=np.where(k,g['air'][l],np.nan),np.where(k,g['process'][l],np.nan),g['wear_counted'][rows]
    return np.column_stack([g['type_code'][rows],A,P,g['speed'][rows],g['torque'][rows],W])
SET={'6 original columns, two-step':(raw,0),'6 original columns, all 5 sensors':(raw,1),'My 6 features, two-step':(mine,0),'My 6 features, all 5 sensors':(mine,1)}
def go(a):
    nm,m,j=a; f,full=SET[nm]
    if full: g['make_features']=lambda r,x,l:f(r,True,l); g['XY']=lambda r:(f(r,True,g['TRAIN_LAST'][r]),g['target'][r])
    else: g['make_features']=f; g['XY']=XY0
    o=g['job'](*j,[m])[0]; return (nm+' | '+m,*o[1:5],np.full(len(o[3]),5) if full else o[5],*o[6:])
if __name__=='__main__':
    J=[(s,k,a,b) for s in range(121,126) for k,(a,b) in enumerate(g['StratifiedGroupKFold'](5,shuffle=True,random_state=s).split(np.zeros(g['N']),g['any_failure'],g['machine']),1)]
    T=[(n,m,j) for m in ('XGBoost','LightGBM','Decision Tree') for n in SET for j in J]
    with mp_.get_context('fork').Pool(int(sys.argv[2])) as p: O=p.map(go,T,chunksize=1)
    pickle.dump(O,open(sys.argv[1],'wb'))
