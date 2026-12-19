from pathlib import Path
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.stats import spearmanr

out=Path('openness')
out.mkdir(exist_ok=True)
s=pd.read_csv('locations.csv',dtype={'key':str})
g=np.load('surface/grid.npz')
assert np.array_equal(g['keys'],s.key)
grids=g['height']
Y,X=np.mgrid[-400:401,-400:401]
D=30*np.hypot(Y,X)
angles=np.deg2rad(np.arange(0,360,5))[:,None]
r=np.arange(30,10001,30)
radii=[300,1000,3000,10000]
def measures(h,i,j,crests):
    a=map_coordinates(h,[i+np.cos(angles)*r/30,j+np.sin(angles)*r/30],order=1)
    dz=a-h[i,j]
    row={}
    for R in radii:
        k=r<=R
        horizon=np.maximum(0,(dz[:,k]/r[k]).max(axis=1))
        row['sky'+str(R)]=np.mean(1/(1+horizon**2))
        row['shield'+str(R)]=np.maximum(0,dz[:,k].max(axis=1)).mean()
        row['tpi'+str(R)]=-np.average(dz[:,k].mean(axis=0),weights=r[k])
    for scale,(y,x) in crests.items():
        row['ridge'+str(scale)]=np.hypot(y-i,x-j).min(initial=3000/30)*30
    return row
rows=[]
for h,t in zip(grids,s.itertuples()):
    crests={}
    for step in [5,15,30]:
        z=gaussian_filter(h,step/3)
        ridge=np.zeros_like(z,dtype=bool)
        for dy,dx in [(1,0),(0,1),(1,1),(1,-1)]:
            shift=(round(step*dy/np.hypot(dx,dy)),round(step*dx/np.hypot(dx,dy)))
            def flank(sign):
                return np.roll(z,[sign*a for a in shift],axis=(0,1))
            ridge|=(np.minimum(z-flank(-1),z-flank(1))>step*30*.03)
        crests[step*30]=np.where(ridge & (D<5000))
    for mode in ['raw','catalog','checked','match300','match1000']:
        i=j=400
        if mode in ['catalog','checked']:
            i+=round(t.north/30)
            j+=round(t.east/30)
            if mode=='checked' and abs(h[i,j]-t.z)+30>=abs(h[400,400]-t.z):i=j=400
        if mode.startswith('match') and abs(h[i,j]-t.z)>100:
            radius=int(mode[5:])
            cost=np.where(D<=radius,abs(h-t.z)+.08*D,np.inf)
            i,j=np.unravel_index(cost.argmin(),cost.shape)
        rows.append(dict(mode_id=mode,key=t.key,dem=h[i,j],move=D[i,j],error=abs(t.z-h[i,j]),
                         dx=(j-400)*30,dy=(i-400)*30,**measures(h,i,j,crests)))
features=pd.DataFrame(rows).merge(s,on='key')
features.to_csv(out/'features.csv',index=False)
groups={k:[c for c in rows[0] if c.startswith(k)] for k in ['tpi','sky','shield','ridge']}
allcols=sum(groups.values(),[])
models={'MCI':[],'height':['z'],'all':allcols,'height_all':['z']+allcols,**groups}
scores=[]
pred=[]
for mode,b in features.groupby('mode_id'):
    for panel,target,penalty in [('main','fog',4),('humid','humid',4),('strong','fog',16),('weak','fog',1),('aligned','fog',4)]:
        z=b[b.error<=100] if panel=='aligned' else b
        x=z[allcols+['z',target,'cif_day']]
        c=x-x.groupby(z.area).transform('mean')
        for area,sub in z.groupby('area'):
            if len(sub)<4:continue
            k=z.area==area
            y=c.loc[k,target].values
            for name,cols in models.items():
                est=c.loc[k,'cif_day'].values.copy()
                if cols:
                    A=c[cols]/c.loc[~k,cols].std().replace(0,1)
                    tr=A.loc[~k].values
                    res=(c[target]-c.cif_day).loc[~k].values
                    est+=A.loc[k].values@np.linalg.solve(tr.T@tr+penalty*np.eye(len(cols)),tr.T@res)
                scores.append([mode,panel,area,name,len(y),100*np.mean((y-est)**2)**.5,spearmanr(y,est).statistic])
                if panel=='main' and name in ['MCI','all']:
                    pred.extend(zip([mode]*len(y),[area]*len(y),[name]*len(y),sub.key,y,est))
a=pd.DataFrame(scores,columns='location panel area model n rmse rho'.split())
a.to_csv(out/'scores.csv',index=False)
a[a.panel=='main'].to_csv(out/'main.csv',index=False)
pd.DataFrame(pred,columns='location area model key actual estimate'.split()).to_csv(out/'pred.csv',index=False)
m=a.groupby(['panel','location','model'])[['rmse','rho']].mean()
m.to_csv(out/'summary.csv')
print(m.loc['main'])
