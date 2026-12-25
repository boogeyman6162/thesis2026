from scheduler import *; import sys,pickle
mode=sys.argv[1]; order='udi' if mode=='udi' else 'date'; D=Data(order)
seeds={'main':[(2026,3000)],'udi':[(2026,3000)],'rep':[(s,s*10) for s in(11,12,13,14)]}[mode]
def job(sd,f):
    k,tr,va,te=f; o={}
    def add(n,det,Cv,Ct,ph=1,hi=1):
        q,c,s=ev(D,det,Cv,va,ph,hi); th=thr(s[D.y[q]==0]); q,c,s=ev(D,det,Ct,te,ph,hi); o[n]=(q,c,s,th)
    det=fitdet(D,tr,'xgb',sd=1); sch=fitsch(D,tr,'xgb'); add('PROPOSED: learned scheduler + history+physics detector',det,run(D,sch,va,20,20),run(D,sch,te,20,20))
    if mode!='rep':
        R=refresh(D,20,20); add('simple rule B+refresh20, same detector',det,R,R)
        rn=rsched(D,99,False); add('random Control, same detector',det,rn,rn)
        fc=np.where(D.pos==0,0,2); add('Fixed C, same detector',det,fc,fc)
    if mode=='main':
        d0=fitdet(D,tr,'xgb',phys=False); s0=fitsch(D,tr,'xgb',phys=False); add('proposed without physics features',d0,run(D,s0,va,20,20,False),run(D,s0,te,20,20,False),0)
        h=traindet(D,tr,'xgb',0,1); add('Lebbie-style: random Control, history detector, no physics',h,rn,rn,0)
    return sd,k,o
J=[(s,f) for s,i in seeds for f in D.folds(s,i)]
R=Parallel(int(sys.argv[2]))(delayed(job)(s,f) for s,f in J); pickle.dump(R,open(f'test_{mode}.pkl','wb'))
for s,_ in seeds:
    print('TEST',mode,'split',s); print(pd.DataFrame({n:summ(D,[o[n] for a,k,o in R if a==s]) for n in R[0][2]}).T.round(4).to_string())
