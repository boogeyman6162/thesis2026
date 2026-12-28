"""Small, easy training matrices in the same two-step design. usage: small_matrix.py SEEDS SETS(comma) MODELS(|) SHARES(comma) OUT.pkl JOBS
Letters: T type, D process-air gap, S speed, Q torque, W wear, A air, p process, P power (torque x speed), X strain (torque x wear). A trailing * = all five sensors every time."""
import sys,os,pickle,multiprocessing as mp_
H=os.path.dirname(os.path.abspath(__file__)); q={'__name__':'m','__file__':H+'/raw_search.py'}; exec(open(H+'/raw_search.py').read(),q); g=q['g']; np=g['np']; XY0=g['XY']
def feat(names):
    def f(r,full,l):
        c=q['cols'](r,full,l); c['p']=c['P']; c['P']=c['Q']*c['S']*2*np.pi/60; c['X']=c['Q']*c['W']; return np.column_stack([c[n] for n in names])
    return f
def go(a):
    s,ns,sh,j=a; f=feat(s.rstrip('*')); full=s.endswith('*'); g['SUSPICIOUS_SHARE']=sh
    g['make_features']=(lambda r,x,l:f(r,True,l)) if full else f; g['XY']=(lambda r:(f(r,True,g['TRAIN_LAST'][r]),g['target'][r])) if full else XY0
    return [(f'{s} | {o[0]} | follow {sh:g}',*o[1:]) for o in g['job'](*j,ns)]
if __name__=='__main__':
    J=[(s,k,a,b) for s in map(int,sys.argv[1].split(',')) for k,(a,b) in enumerate(g['StratifiedGroupKFold'](5,shuffle=True,random_state=s).split(np.zeros(g['N']),g['any_failure'],g['machine']),1)]
    with mp_.get_context('fork').Pool(int(sys.argv[6])) as p: O=sum(p.map(go,[(f,sys.argv[3].split('|'),float(h),j) for f in sys.argv[2].split(',') for h in sys.argv[4].split(',') for j in J],chunksize=1),[])
    pickle.dump(O,open(sys.argv[5],'wb'))
