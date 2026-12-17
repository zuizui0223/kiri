# Reuse the exact fitted out-of-radius forecasts. No additional tuning.
from modis_weather import *
from multi_year import region
with open('ground_sensitivity.csv','w') as f:
 w=csv.writer(f);w.writerow('panel n blocks base_mae_pp sat_mae_pp improvement_pp lo hi improved_sites rho_sat rho_base_error_sat'.split())
 for group,mask in [('all',np.ones(len(S),bool)),('high',np.isin(S,target)),('low',~np.isin(S,target)),('high2017',np.isin(S,target))]:
    ids=np.where(mask)[0]
    if group=='high2017':
        B=load('y2017')
        v=np.array([[B[S[i]][:,1].sum()/B[S[i]][:,0].sum() for i in ids]])
    else:v=obs[:,ids]
    errors=100*np.nanmean(abs(v[:,:,None]-preds[ids,:2]),axis=0)
    d=errors[:,0]-errors[:,1]
    G=np.unique([region(S[i]) for i in ids],axis=0,return_inverse=True)[1].ravel()
    sums=np.array([[sum(G==j),d[G==j].sum()] for j in np.unique(G)])
    bs=sums[np.random.default_rng(754).integers(len(sums),size=(4999,len(sums)))].sum(1)
    w.writerow([group,len(ids),len(sums),*errors.mean(0),d.mean(),*np.percentile(bs[:,1]/bs[:,0],[2.5,97.5]),sum(d>0),spearmanr(a[ids,8],np.nanmean(v,0)).statistic,spearmanr(a[ids,8],np.nanmean(v,0)-preds[ids,0]).statistic])
errors=100*np.nanmean(abs(obs[:,:,None]-preds[:,:2]),axis=0)
d=errors[:,0]-errors[:,1]
with open('station_influence.csv','w') as f:
 w=csv.writer(f);w.writerow('station high base_mae_pp sat_mae_pp gain_pp other56_gain_pp'.split())
 for i in np.argsort(-d):
    w.writerow([S[i],int(S[i] in target),*errors[i],d[i],np.delete(d,i).mean()])
    if S[i] in target:print(S[i],R[S[i]][:5],d[i])
# Constrain each test feature to its training range; fit on log odds.
from scipy.special import expit,logit
pp=[]
for i,s in enumerate(S):
    tr=np.array([km(s,j)>150 for j in S])
    row=[]
    for b in [base,np.c_[base,a[:,8]],np.c_[base,a[:,15],a[:,8]]]:
        model=make_pipeline(StandardScaler(),Ridge(alpha=10)).fit(b[tr],logit(np.exp(y[tr])))
        row.append(expit(model.predict(b[i:i+1].clip(b[tr].min(0),b[tr].max(0)))[0]))
    pp.append(row)
pp=np.array(pp)
err=100*np.nanmean(abs(obs[:,:,None]-pp),axis=0)
with open('bounded.csv','w') as f:
 w=csv.writer(f);w.writerow('panel model n mae_pp rho max_pred_pp'.split())
 for label,h in [('all',np.ones(len(S),bool)),('high',np.isin(S,target)),('except_Nikko',np.array(S)!='47690099999')]:
    for j,name in enumerate(['base','sat','sat_coverage']):
        w.writerow([label,name,h.sum(),err[h,j].mean(),spearmanr(pp[h,j],np.nanmean(obs[:,h],0)).statistic,100*pp[h,j].max()])
