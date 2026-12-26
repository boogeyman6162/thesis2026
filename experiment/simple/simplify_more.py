"Can the one-model design be made simpler? Columns, training rows (splits 81-83) . usage: part nparts"
import simple,confirm; from confirm import *
C6=COL['6 physics']; dr=lambda *a:[x for x in C6 if x not in a]
V={'6 col, 2 rows (now)':(C6,[Bm,ALL]),'6 col, 1 row':(C6,[ALL]),'5 col no Wear, 1 row':(dr('wear'),[ALL]),'5 col no Type, 1 row':(dr('type'),[ALL]),'5 col no Speed, 1 row':(dr('speed'),[ALL]),'4 col no Wear/Type, 1 row':(dr('wear','type'),[ALL]),'5 col no Wear, 2 rows':(dr('wear'),[Bm,ALL]),'4 col no Wear/Type, 2 rows':(dr('wear','type'),[Bm,ALL])}
if __name__=='__main__':
    p,n=int(sys.argv[1]),int(sys.argv[2]); D=prep('date'); O=[]
    for s,k,tv,te in [(s,k,tv,te) for s in(81,82,83) for k,(tv,te) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=s).split(D.X,D.y,D.g),1)][p::n]:
        inn=[(tv[a],tv[b]) for a,b in StratifiedGroupKFold(4,shuffle=True,random_state=3000+k).split(tv,D.y[tv],D.g[tv])]
        for v,(c,W) in V.items():
            m,sh=fit(D,tv,c,True,W); g=[(fit(D,a,c,True,W)[0],b) for a,b in inn]; ab=np.concatenate([two(D,mm,b,c,True,1e9,ALL)[1] for mm,b in g]); u=np.quantile(ab,.9)
            z=np.concatenate([x[D.y[q]==0] for q,x,_ in [two(D,mm,b,c,True,u,ALL) for mm,b in g]]); O.append((v,s,0,k,*two(D,m,te,c,True,u,ALL),{f:thr(z,f) for f in FP},sh))
    pickle.dump(O,open(f'simp_date_{p}.pkl','wb'))
