import pandas as pd,numpy as np
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr
d=pd.read_csv('predictions.csv.gz',dtype={'STATION':str})
out=[];cal=[]
for region,x in [('all',d),*d.groupby('region')]:
    for model in ['baseline','humidity','p_nogate','h_pair']:
        per=[roc_auc_score(z.fog,z[model]) for _,z in x.groupby('STATION') if z.fog.nunique()==2]
        freq=x.groupby('STATION')[['fog',model]].mean()
        out.append([region,model,len(freq),len(per),np.mean(per),np.median(per),spearmanr(freq.fog,freq[model]).statistic,100*(freq.fog-freq[model]).abs().mean()])
        for key,g in x.groupby(pd.cut(x[model],[0,.01,.025,.05,.1,.2,.5,1],include_lowest=True),observed=True):
            cal.append([region,model,str(key),len(g),int(g.fog.sum()),g[model].mean(),g.fog.mean()])
pd.DataFrame(out,columns='region model n_sites both_classes mean_site_auc median_site_auc station_rho mae_pp'.split()).to_csv('station.csv',index=False,float_format='%.7f')
pd.DataFrame(cal,columns='region model bin n fog predicted observed'.split()).to_csv('calibration.csv',index=False,float_format='%.7f')
