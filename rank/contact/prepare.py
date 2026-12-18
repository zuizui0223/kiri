import pandas as pd, numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,average_precision_score
from sklearn.preprocessing import StandardScaler
from scipy.stats import spearmanr
def read(path):
    return pd.read_csv(path,dtype={'STATION':str},parse_dates=['slot'])
raw=read('probabilities.csv.gz')
raw=raw.join(pd.read_csv('derived.csv',index_col='idx'))
sat=pd.concat([read(f'scan{i}.csv') for i in range(12)])
d=raw.merge(sat,on=['STATION','slot'],validate='one_to_one')
assert (d.fog==d.y).all()
print(len(raw),len(d),d.slot.nunique(),d[['mask','low','mask3','low3','mask11','low11']].isna().sum())
d=d.dropna(subset=['mask3','low3','mask11','low11']).reset_index(drop=True)
d=d.dropna(subset=['up','down']).reset_index(drop=True)
assert (d.source==d.mask_key).all() and np.allclose(d.mask_check,d.mask11)
d['md']=d.mask3-d.mask11
d['ld']=d.low3-d.low11
d['date']=d.slot.dt.date
print(len(d),d.y.sum(),d.STATION.nunique(),d.date.nunique(),d.slot.nunique())
time=['season','h9','h18']
base=['mci','root']+time
local=['mask3','low3']
context=['md','ld']

def terms(flow,cloud):
    cols=[flow,cloud,'lift']
    for a,b in [(flow,cloud),(flow,'lift'),(cloud,'lift')]:
        d[a+b]=d[a]*d[b]
        cols.append(a+b)
    key=flow+cloud+'lift'
    d[key]=d[flow]*d[cloud]*d.lift
    return cols+[key]
up=terms('moist','up')

