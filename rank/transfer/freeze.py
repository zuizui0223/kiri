import numpy as np,pandas as pd,json
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
s=pd.read_csv('../contact/repeat_sites.csv',dtype={'STATION':str})
assert s.STATION.nunique()==42 and len(s)==84
met=['mci','rh','lcl','speed','nd2']
spec={'met':met,'flow9':met+['lift','up','H','mask3'],'mci_cal':['mci']}
models={}
for k,f in spec.items():
 sc=StandardScaler().fit(s[f])
 X=sc.transform(s[f]).clip(-4,4)
 y=np.log(s.matched.values+.001)
 model=Ridge(alpha=30).fit(X,y)
 models[k]=dict(cols=f,mean=sc.mean_.tolist(),scale=sc.scale_.tolist(),beta=model.coef_.tolist(),bias=model.intercept_,smear=np.exp(y-model.predict(X)).mean())
open('ridge.json','w').write(json.dumps(models,indent=2)+'\n')
