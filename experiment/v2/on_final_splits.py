"Earlier designs (10/13 and 8/11 columns) on the final test splits 71-75. usage: order part nparts"
from decide import *
FQ=(.0025,.005,.01,.02); NM_={'big (det 16x10, sch 12x13)':'EARLIER 10/13 columns (big)','small, 8 columns (no torque,temp_age)':'EARLIER 8/11 columns (small)'}
def go(D,n,s,k,tv,te):
    cf=CF[n]; N=cf[0]; det,ds=det_(D,tv,cf); sc,ss=sch_(D,tv,cf); Cv,Ct=run_(D,sc,tv,N),run_(D,sc,te,N); z=[]
    for a,b in StratifiedGroupKFold(4,shuffle=True,random_state=3000+k).split(tv,D.y[tv],D.g[tv]): q,c,x=ev_(D,det_(D,tv[a],cf)[0],Cv,tv[b],N); z.append(x[D.y[q]==0])
    q,c,x=ev_(D,det,Ct,te,N); z=np.concatenate(z); return NM_[n],s,0,k,q,x,c,{f:thr(z,f) for f in FQ},ds,ss
if __name__=='__main__':
    od,p,m=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); D=prep(Data(od)); J=[(n,s,k,*x) for s in(71,72,73,74,75) for k,x in splits(D,s) for n in NM_][p::m]
    pickle.dump([go(D,*j) for j in J],open(f'../final/earlier_{od}_{p}.pkl','wb'))
