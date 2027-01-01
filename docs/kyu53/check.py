import pandas as pd
m=pd.read_csv('mountains.csv').query("panel=='four' and mode=='year'")
rows=[]
for site in sorted(m.site.unique()):
 t=m[m.site!=site].groupby('model')[['mae','concord']].mean()
 for model in ['moe','equal']:
  for ref in ['v13','stable50']:
   d=t.loc[model]-t.loc[ref]
   rows.append([site,model,ref,d.mae,d.concord,d.mae<0 and d.concord>0])
df=pd.DataFrame(rows,columns=['omitted','model','reference','delta_mae','delta_concord','both'])
df.to_csv('leave_out.csv',index=False)
print(df.to_string(index=False))
