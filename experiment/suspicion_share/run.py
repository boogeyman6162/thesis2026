"""Random Forest two-step (COLAB_SYSTEM_FINAL.ipynb): what if the suspicion share is not 10%?
Run from the repository root."""
import json
c=[''.join(x['source']) for x in json.load(open('master_code/COLAB_SYSTEM_FINAL.ipynb'))['cells'] if x['cell_type']=='code']
exec('\n'.join(x for x in c if any(k in x for k in ['pmdi =','def get_features','def inspect','def find_limits','def add_features','def rf_model'])).replace('run("Random Forest", rf_model)',''))
SHARES=[0.02,0.05,0.10,0.15,0.20,0.30]
def job(s,f,tr,te):
    kf=StratifiedGroupKFold(4,shuffle=True,random_state=3000+f)
    parts=[(train(rf_model,tr[a]),tr[b]) for a,b in kf.split(tr,target[tr],machine[tr])]
    step1=np.concatenate([inspect(m,r,1)[0][visit[r]>0] for m,r in parts]); final=train(rf_model,tr); out=[]
    for q in SHARES:
        l1=np.quantile(step1,1-q)
        z=np.sort(np.concatenate([inspect(m,r,l1)[0][target[r]==0] for m,r in parts]))[::-1]; l2=z[int(.01*len(z))]
        risk,k=inspect(final,te,l1)
        out.append(pd.DataFrame(dict(share=q,seed=s,fail=target[te],alarm=risk>l2,count=k,limit1=l1)))
    return pd.concat(out)
d=pd.concat(Parallel(n_jobs=-1)(delayed(job)(s,f,tr,te) for s in range(121,126) for f,(tr,te) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=s).split(data,target,machine),1)))
rows=[]
for (q,s),g in d.groupby(['share','seed']): rows.append({'share':q,**get_score(g),'limit1':g.limit1.mean()})
print(pd.DataFrame(rows).groupby('share').mean().round(3).to_string())
