from method import *; from sklearn.model_selection import cross_val_predict
D=prep(Data('udi')); d=D.d; q=D.pos>0; f=q&(D.det==1); tw=d.Diagnostic.values=='Tool Wear Failure'
print('scored rule failures',f.sum(),'non-TWF',(f&~tw).sum(),'share',(f&~tw).sum()/f.sum())
nm=q&(D.y==0); w=D.X[:,4]
for b in(.005,.01,.02):   # every formula failure caught with zero false alarms; whole budget spent on highest wear
    th=np.sort(w[nm])[::-1][int(b*nm.sum())]; print('budget',b,'ceiling',((f&~tw).sum()+(f&tw&(w>th)).sum())/f.sum())
