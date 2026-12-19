import numpy as np,pandas as pd,json,sys
a=pd.read_csv(sys.argv[1])
cols=['net','gain','final','ridge','angle']
assert len(a)==a.key.nunique()==36 and set(a.direction)=={'mean'}
b=a[cols+['fog','cif_day']]
c=b-b.groupby(a.area).transform('mean')
sd=c[cols].std()
x=(c[cols]/sd).values
coef=np.linalg.solve(x.T@x+4*np.eye(5),x.T@(c.fog-c.cif_day).values)/sd
print(json.dumps(coef.to_dict(),indent=2))
