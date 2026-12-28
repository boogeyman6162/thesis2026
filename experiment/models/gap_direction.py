"""Version without products (Type, Speed, Torque, Wear, Gap): one model per failure cause that is told only the DIRECTION of each column
(for example, more wear never lowers the overstrain risk), never a formula or a limit. usage: as gap_methods.py"""
import sys,os
H=os.path.dirname(os.path.abspath(__file__)); G={'__name__':'gm','__file__':H+'/gap_methods.py'}; exec(open(H+'/gap_methods.py').read(),G); globals().update({k:v for k,v in G.items() if not k.startswith('__')})
# columns: Type Speed Torque Wear Gap | causes 1 heat, 2 power (too high), 3 overstrain, 4 tool wear, 5 power (too low)
DIR={1:(0,-1,0,0,-1),2:(0,1,1,0,0),3:(-1,0,1,1,0),4:(0,0,0,1,0),5:(0,-1,-1,0,0)}
class Dir:
    def __init__(s,mk,use=True): s.mk=mk; s.use=use
    def fit(s,X,y):
        y=y.copy(); y[(y==2)&(X[:,2]<np.median(X[:,2]))]=5
        s.m=[s.mk(DIR[c] if s.use else (0,)*5).fit(X,(y==c).astype(int)) for c in DIR]; return s
    def predict_proba(s,X): return two(1-np.prod([1-p1(m,X) for m in s.m],0))
class Kern:                                   # smooth models per cause: SVM with a polynomial kernel
    def __init__(s,C,deg): s.C=C; s.d=deg
    def fit(s,X,y):
        y=y.copy(); y[(y==2)&(X[:,2]<np.median(X[:,2]))]=5; s.m=[g['sc'](g['SVC'](C=s.C,kernel='poly',degree=s.d,coef0=1,gamma=.2)).fit(X,(y==c).astype(int)) for c in DIR]; return s
    def predict_proba(s,X): return two(1-np.prod([1-1/(1+np.exp(-2*m.decision_function(X))) for m in s.m],0))
def ed(**k): return lambda d:g['rf'](ET,**{'max_features':None,'monotonic_cst':list(d),**k})
def rd(**k): return lambda d:g['rf'](g['RandomForestClassifier'],**{'monotonic_cst':list(d),**k})
def xd(**k): return lambda d:g['xg'](**{'n_estimators':300,'monotone_constraints':tuple(d),**k})
B.update({'ET direction':lambda:Dir(ed()),'ET direction leaf1':lambda:Dir(ed(min_samples_leaf=1)),'ET 5 causes, no direction':lambda:Dir(ed(),False),'RF direction':lambda:Dir(rd()),'RF direction all':lambda:Dir(rd(max_features=None)),
'XGB direction':lambda:Dir(xd()),'XGB direction d3 600':lambda:Dir(xd(max_depth=3,n_estimators=600)),'SVM poly2':lambda:Kern(100,2),'SVM poly3':lambda:Kern(100,3)})
M.update({'Vote: ET + XGB direction':['ET direction','XGB direction'],'Vote: ET direction + SVM poly2':['ET direction','SVM poly2'],'Vote: ET + XGB direction + SVM poly2':['ET direction','XGB direction','SVM poly2']})
M.update({'Vote: ET 5 causes + SVM poly2':['ET 5 causes, no direction','SVM poly2'],'Vote: ET 5 causes + SVM poly2 + XGB direction':['ET 5 causes, no direction','SVM poly2','XGB direction']})
B.update({'SVM single d4':lambda:One(100,4),'SVM single d3':lambda:One(100,3)})
class One:                                    # one SVM for all failures
    def __init__(s,C,d): s.C=C; s.d=d
    def fit(s,X,y): s.m=g['sc'](g['SVC'](C=s.C,kernel='poly',degree=s.d,coef0=1,gamma=.2)).fit(X,(y>0).astype(int)); return s
    def predict_proba(s,X): return two(1/(1+np.exp(-2*s.m.decision_function(X))))
M.update({'Vote: ET (one model) + SVM per cause':['ET (now)','SVM poly2'],'Vote: ET (one model) + one SVM d4':['ET (now)','SVM single d4'],'Vote: ET (one model) + one SVM d3':['ET (now)','SVM single d3']})
if os.environ.get('FULL'): g['make_features']=lambda r,full,l:f(r,True,l); XY_=g['XY']; g['XY']=lambda r:(np.vstack([f(r,True,VIEWS[0][r])]*2),np.tile(CAUSE[r],2))   # reference: all five sensors every time
NEW=['ET direction','ET direction leaf1','ET 5 causes, no direction','RF direction','RF direction all','XGB direction','XGB direction d3 600','SVM poly2','SVM poly3','Vote: ET + XGB direction','Vote: ET direction + SVM poly2','Vote: ET + XGB direction + SVM poly2']
go0=go
def go(a): return go0(a)
if __name__=='__main__':
    ns=['ET (now)']+NEW if sys.argv[2]=='all' else sys.argv[2].split('|')
    J=[(s,k,a,b) for s in map(int,sys.argv[1].split(',')) for k,(a,b) in enumerate(g['StratifiedGroupKFold'](5,shuffle=True,random_state=s).split(np.zeros(N),g['any_failure'],g['machine']),1)]
    with mp_.get_context('fork').Pool(int(sys.argv[6])) as p: O=sum(p.map(go,[(ns,float(h),int(v),j) for h in sys.argv[3].split(',') for v in sys.argv[4].split(',') for j in J],chunksize=1),[])
    pickle.dump(O,open(sys.argv[5],'wb'))
