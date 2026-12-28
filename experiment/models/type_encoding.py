"""Type as one-hot, 0/1/2 or 1/2/3, without power. usage: type_encoding.py SEEDS MODELS OUT.pkl JOBS
gap: Type, Speed, Torque, Wear, Gap.  old-power: the earlier 6 features without power (Type, Speed, Gap, Torque x Wear, Temp_age)."""
import os; E={'__name__':'e','__file__':os.path.join(os.path.dirname(os.path.abspath(__file__)),'easy_features.py')}
exec(open(E['__file__']).read(),E); np=E['np']; cols=E['cols']; H={'gap':'SQWD','old-power':'SDLG'}
def enc(base,how):
    def f(r,full,last):
        c=cols(r,full,last); t=c['T']; T=[t==0,t==1,t==2] if how=='one-hot' else [t+(how=='1/2/3')]
        return np.column_stack([*T,*[c[k] for k in H[base]]]).astype(float)
    return f
E['SETS'].update({f'{b} {h}':enc(b,h) for b in H for h in('one-hot','0/1/2','1/2/3')})
def go(a): return E['go'](a)
if __name__=='__main__':
    import sys,pickle,multiprocessing as mp; g=E['g']
    J=[(s,k,a,b) for s in map(int,sys.argv[1].split(',')) for k,(a,b) in enumerate(g['StratifiedGroupKFold'](5,shuffle=True,random_state=s).split(np.zeros(g['N']),g['any_failure'],g['machine']),1)]
    with mp.get_context('fork').Pool(int(sys.argv[4])) as p: O=sum(p.map(go,[(f'{b} {h}',sys.argv[2].split('|'),j) for b in H for h in('one-hot','0/1/2','1/2/3') for j in J],chunksize=1),[])
    pickle.dump(O,open(sys.argv[3],'wb'))
