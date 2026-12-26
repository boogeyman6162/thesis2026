"Train the 4-column model on Control A/B/C views instead of B + all (splits 111-115). usage: order part nparts"
import simple,confirm; from confirm import *
C4=['speed','dT','power','strain']; A_,B_,C_=CTL; V={'B + all (now)':[B_,ALL],'A,B,C':[A_,B_,C_],'A,B,C + all':[A_,B_,C_,ALL]}
def rot(D,m,idx,kind):
    "one Control per inspection, no second step: rotate A,B,C or random"
    c=D.pos%3 if kind=='rotate' else np.random.default_rng(7).integers(0,3,len(D.X)); q=idx[D.pos[idx]>0]; st=lastT(D,c==0)[q]; x=np.zeros(len(q))
    for k in range(3): w=c[q]==k; x[w]=sc(m,feats(D,q[w],CTL[k],st[w],C4))
    return q,x,np.array([3,2,2])[c[q]]
if __name__=='__main__':
    od,p,n=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); D=prep(od); O=[]
    for s,k,tv,te in [(s,k,tv,te) for s in(111,112,113,114,115) for k,(tv,te) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=s).split(D.X,D.y,D.g),1)][p::n]:
        inn=[(tv[a],tv[b]) for a,b in StratifiedGroupKFold(4,shuffle=True,random_state=3000+k).split(tv,D.y[tv],D.g[tv])]
        for v,W in V.items():
            m,sh=fit(D,tv,C4,True,W); g=[(fit(D,a,C4,True,W)[0],b) for a,b in inn]; u=np.quantile(np.concatenate([two(D,mm,b,C4,True,1e9,ALL)[1] for mm,b in g]),.9)
            Q={'two-step':lambda mm,b:two(D,mm,b,C4,True,u,ALL),'always B':lambda mm,b:two(D,mm,b,C4,True,1e9,ALL),'rotate A,B,C':lambda mm,b:rot(D,mm,b,'rotate'),'random A/B/C':lambda mm,b:rot(D,mm,b,'random')}
            for l,f in Q.items():
                if v=='B + all (now)' and l[0]=='r': continue
                z=np.concatenate([x[D.y[q]==0] for q,x,_ in [f(mm,b) for mm,b in g]]); O.append((f'trained on {v} | {l}',s,0,k,*f(m,te),{a:thr(z,a) for a in FP},sh))
    pickle.dump(O,open(f'abc_{od}_{p}.pkl','wb'))
