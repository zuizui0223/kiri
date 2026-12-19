import pandas as pd,numpy as np,sys
region=sys.argv[1]
d=pd.read_csv('in/grid.csv')
S,L=[pd.read_csv('in/'+i+'.csv.gz') for i in 'SL']
print(region,S.shape,L.shape)
rows=[]
for s,l in [('2023','2024'),('2024','2023'),('','')]:
 a,b=S.filter(regex='^'+s),L.filter(regex='^'+l)
 if not s:
  common=set(a)&set(b)
  a,b=a.drop(columns=list(common)),b.drop(columns=list(common))
 def monthly(f):
  g=f.T.groupby([c[5:7] for c in f]).mean().T
  return g
 A,B=monthly(a),monthly(b)
 m=sorted(set(A)&set(B))
 t=d[['x','y','z']].copy()
 t['S']=A[m].mean(axis=1,skipna=False)
 t['L']=B[m].mean(axis=1,skipna=False)
 t=t[t.z>=300].dropna()
 t['block']=((t.x-d.x.min())/.032).round(6).astype(int)*10+((t.y-d.y.min())/.032).round(6).astype(int)
 for width in [50,20]:
  g=t.z//width
  r=t[['S','L']]-t.groupby(g)[['S','L']].transform('mean')
  r=r[g.map(g.value_counts())>=5]
  c=r.corr().iloc[0,1]
  bs=[]
  for k in t.block.unique():
   h=r[t.loc[r.index,'block']!=k]
   bs.append(h.corr().iloc[0,1])
  row=[s or 'distinct',l or 'distinct',len(m),width,len(r),round(c,4),round(min(bs),4),round(max(bs),4)]
  rows.append(row);print(row)
pd.DataFrame(rows,columns=['S','L','months','band','n','r','drop_min','drop_max']).to_csv('out/cross.csv',index=False)
