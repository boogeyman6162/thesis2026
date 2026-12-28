"""Which label should the model learn from? Type, Speed, Torque, Wear, Gap + Extra Trees. The score always uses the AI4I 2020 label.
usage: train_label.py SEEDS OUT.pkl JOBS"""
import sys,os,pickle,multiprocessing as mp_
H=os.path.dirname(os.path.abspath(__file__)); q={'__name__':'m','__file__':H+'/small_matrix.py'}; exec(open(H+'/small_matrix.py').read(),q); g=q['g']; np=g['np']
Y={'PMDI, 4 known causes (now)':(g['target'],g['any_failure']),'2020 Machine failure':(g['failure_2020'],g['any_failure']),'PMDI, all failures':(g['any_failure'],g['any_failure'])}
def go(a):
    n,j=a; g['target'],g['any_failure']=Y[n]
    return [(n,*o[1:]) for o in q['go'](('TSQWD',['Extra Trees (all features)'],.1,j))]
if __name__=='__main__':
    J=[(s,k,a,b) for s in map(int,sys.argv[1].split(',')) for k,(a,b) in enumerate(g['StratifiedGroupKFold'](5,shuffle=True,random_state=s).split(np.zeros(g['N']),g['any_failure'],g['machine']),1)]
    with mp_.get_context('fork').Pool(int(sys.argv[3])) as p: O=sum(p.map(go,[(n,j) for n in Y for j in J],chunksize=1),[])
    pickle.dump(O,open(sys.argv[2],'wb'))
