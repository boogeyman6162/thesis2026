"Leak checks on master_code/COLAB_FINAL_5_features.txt itself: scramble what the method must not see, scores must stay the same."
import re,os,numpy as np
s=open('master_code/COLAB_FINAL_5_features.txt').read(); s=re.sub(r'^!pip.*$','',s,flags=re.M); s=s[:s.index('# ===== BLOCK 6')].replace('run("Extra Trees", et_model)','')
g={}; exec(s,g); n=g['n']; rng=np.random.default_rng(5); shared=changed=tot=ch2=tot2=chf=totf=0
print('missing sensor values:',int(g['df'].iloc[:,:9].isna().sum().sum()),'| rows',n,'| duplicate UDI',int(g['df'].UDI.duplicated().sum()))
folds=list(g['StratifiedGroupKFold'](5,shuffle=True,random_state=121).split(np.zeros(n),g['any_fail'],g['machine']))
for f,(tr,te) in enumerate(folds,1):
    shared+=len(set(g['machine'][tr])&set(g['machine'][te])); m=g['train'](g['et_model'],tr); L=g['find_limits'](g['et_model'],tr,f); rows,risk,sen=g['inspect'](m,te,L[0])
    keep={k:g[k].copy() for k in('air','process','wear','target','any_fail','real_fail','speed','torque')}
    # 1: scramble ALL test labels, retrain, relearn limits
    for k in('target','any_fail','real_fail'): g[k][te]=rng.permutation(g[k][te])
    m2=g['train'](g['et_model'],tr); L2=g['find_limits'](g['et_model'],tr,f); r2=g['inspect'](m2,te,L2[0])[1]; changed+=int((r2!=risk).sum())+(L!=L2); tot+=len(rows)
    for k in keep: g[k][:]=keep[k]
    # 2: scramble the 3 sensors of inspections that stopped at step 1
    u=rows[sen==2]
    for k in('air','process','wear'): g[k][u]=rng.uniform(0,900,len(u))
    r3=g['inspect'](m,te,L[0])[1]; ch2+=int((r3!=risk).sum()); tot2+=len(rows)
    for k in keep: g[k][:]=keep[k]
    # 3: scramble every sensor in the second half of each machine's life, first half must not change
    size=np.bincount(g['machine'],minlength=g['machine'].max()+1)[g['machine']]; late=g['visit']>=size//2; w=te[late[te]]
    for k in('air','process','wear','speed','torque'): g[k][w]=rng.uniform(1,900,len(w))
    r4=g['inspect'](m,te,L[0])[1]; e=~late[rows]; chf+=int((r4[e]!=risk[e]).sum()); totf+=int(e.sum())
    for k in keep: g[k][:]=keep[k]
print('machines in both train and test:',shared); print(f'changed after scrambling test labels: {changed} of {tot}'); print(f'changed after scrambling unmeasured sensors: {ch2} of {tot2}'); print(f'changed after scrambling the future: {chf} of {totf}')
