from pathlib import Path
exec(Path('lag/inv_fit.py').read_text().split('p=[]')[0])
v=d[d.year==2024]
models={'common':[],'strength':['strength'],'heights':geom[:3],'geometry':geom,'seaGeometry':['sea150']+geom,'interaction':['sea150']+geom}
rows=[]
for omit in ['none']+sorted(v.region.unique())+['both']:
 omitset={'Alaska','Hawaii'} if omit=='both' else {omit}
 s=v[~v.region.isin(omitset)]
 for r,t in s.groupby('region'):
  a=s[s.region!=r]
  for k,cols in models.items():
   p=fit(a,t,cols,k=='interaction')
   rows.append([omit,r,k,100*abs(p-t.matched.values).mean()])
m=pd.DataFrame(rows,columns=['omit','region','model','MAE'])
u=m.groupby(['omit','model']).MAE.mean().unstack()
u.to_csv(out/'robust.csv')
print(u.round(4))
