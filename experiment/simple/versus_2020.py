"Score the 5-feature results against the original AI4I 2020 'Machine failure' label, as in Matzka 2020"
from data import *; import pickle,glob
a=pd.read_csv('../../ai4i2020.csv',encoding='utf-8-sig').set_index('UDI')['Machine failure']; r=[]
for od in('date','udi'):
    D=Data(od); mf=a.loc[D.d.UDI.values].values
    for pat,seeds in(('f4','111-115'),('six','121-125')):
        O=sum([pickle.load(open(f,'rb')) for f in glob.glob(f'{pat}_{od}_*.pkl')],[])
        for v in sorted({o[0] for o in O if o[0].startswith('5 ')}):
            for f in(.01,.02,.005):
                R=[]
                for s in sorted({o[1] for o in O}):
                    w=[o for o in O if o[0]==v and o[1]==s]; q=np.concatenate([o[4] for o in w]); al=np.concatenate([o[5]>=o[7][f] for o in w]); y=mf[q]==1; n=np.concatenate([o[6] for o in w]); R.append((al[y].mean(),(al==y).mean(),al[~y].mean(),y[al].mean(),n.mean(),y.sum(),(al&y).sum(),(al&~y).sum(),len(q)))
                r.append((od,seeds,v,f,*np.round(np.mean(R,0)*np.r_[[100]*4,[1]*5],2)))
print(pd.DataFrame(r,columns='order splits design limit recall acc FPR prec sensors failures caught false_alarms rows'.split()).to_string())
TP,FN,FP_,TN=294,45,121,9540; print('Matzka recall %.2f acc %.2f FPR %.2f prec %.2f'%(100*TP/(TP+FN),100*(TP+TN)/1e4,100*FP_/(FP_+TN),100*TP/(TP+FP_)))
