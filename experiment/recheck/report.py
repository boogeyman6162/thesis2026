"usage: report.py DIR   (pickles from recheck.py). Label: AI4I 2020 Machine failure"
import sys,glob,pickle,numpy as np,pandas as pd,os
d=sys.argv[1]; H=os.path.dirname(os.path.abspath(__file__)); pd.set_option('display.width',250)
def rd(pat):
    o=[]
    for f in sorted(glob.glob(d+'/'+pat)): O,mf,g,dg=pickle.load(open(f,'rb')); o+=O
    return o,mf,g,dg
def tab(O,mf,g,dg,ref):
    r=[]; HIT={}
    for v in dict.fromkeys(o[0] for o in O):
        for s in sorted({o[1] for o in O if o[0]==v}):
            w=[o for o in O if o[0]==v and o[1]==s]; assert len(w)==5; q,n=[np.concatenate([o[j] for o in w]) for j in(3,5)]; assert len(set(q))==len(q)==9880; y=mf[q]==1
            for l in w[0][4]:
                a=np.concatenate([o[4][l] for o in w]); r.append(dict(method=v,limit=l*100,sensors=n.mean(),recall=a[y].mean()*100,acc=(a==y).mean()*100,FPR=a[~y].mean()*100,prec=100*y[a].mean() if a.any() else np.nan,caught=(a&y).sum(),wrong=(a&~y).sum(),**{k:a[dg[q]==f].mean()*100 for k,f in dict(Heat='Heat Dissipation Failure',Power='Power Failure',Over='Overstrain Failure',ToolWear='Tool Wear Failure').items()}))
                if l==.01: HIT.setdefault(v,[]).append(pd.Series(a[y].astype(float),index=q[y]))
    t=pd.DataFrame(r); print(t.groupby(['limit','method'],sort=False).mean().round(2).to_string()); t1=t[t.limit==1]; print('recall per repeat of',ref,t1[t1.method==ref].recall.round(1).tolist())
    M={v:pd.concat(h,axis=1).mean(axis=1) for v,h in HIT.items()}; ix=M[ref].index; gr=g[ix]; G=np.unique(gr); I=np.random.default_rng(0).integers(0,len(G),(10000,len(G))); n=np.array([(gr==k).sum() for k in G]); S=lambda h:np.array([h.loc[ix].values[gr==k].sum() for k in G]); D=n[I].sum(1)
    for v in M: b=100*S(M[v])[I].sum(1)/D; e=100*(S(M[ref])-S(M[v]))[I].sum(1)/D; print('%-34s recall 95%% CI [%.1f, %.1f]   proposed minus this %+.1f [%.1f, %.1f]'%(v,*np.percentile(b,[2.5,97.5]),100*(M[ref]-M[v].loc[ix]).mean(),*np.percentile(e,[2.5,97.5])))
if len(sys.argv)<3: A=rd('rk_main_*.pkl'); B=rd('rk_mod_*.pkl'); print('=== splits 121-125, scikit-learn 1.6.1 / xgboost 3.5.0 (Colab setup)'); tab(A[0]+B[0],*A[1:],'PROPOSED two-step XGBoost')
if len(sys.argv)<3: sys.exit()
C=rd('rk_old_*.pkl'); W=pickle.load(open(H+'/../final/orig_date.pkl','rb')); old=[('ORIGINAL thesis (16-feature detector + 31-feature scheduler)',o[1],o[3],o[4],{f:o[5]>=o[7][f] for f in(.005,.01,.02)},np.array([3,2,2])[o[6]]) for o in W]
print('\n=== same splits 71-75 as the original thesis method (scikit-learn 1.10)'); tab([o for o in C[0] if o[0].startswith('PROP')]+old,*C[1:],'PROPOSED two-step XGBoost')
