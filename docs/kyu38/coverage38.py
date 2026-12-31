import pandas as pd
d=pd.read_csv('test37/predictions.csv')
d=d[(d.model=='v12')&d.period.str.isnumeric()].drop_duplicates(['site','cell'])
d['band']=pd.cut(d.dsm,[600,700,800,900,1000,1200,1500,2000],right=False)
print(pd.crosstab(d.band,d.site,dropna=False).to_csv())
