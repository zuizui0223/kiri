import numpy as np,pandas as pd,requests,hashlib
from rasterio.io import MemoryFile
from scipy.ndimage import gaussian_filter
sites=pd.read_csv('docs/within_column/external/terrain.csv')
rows=[]
for r in sites.query("version=='reference' and level=='h'").itertuples():
    res=requests.get(r.url,timeout=120)
    res.raise_for_status()
    assert hashlib.sha256(res.content).hexdigest()==r.sha256
    with MemoryFile(res.content) as m,m.open() as ds:
        i,j=ds.index(r.lon,r.lat)
        win=((i-190,i+191),(j-190,j+191))
        h=ds.read(1,window=win,masked=True).astype(float).filled(np.nan)
        t=ds.window_transform(win)
    dx=111200*np.cos(np.radians(r.lat))*t.a
    dy=-111200*t.e
    y,x=np.indices(h.shape)
    east=(t.c+(x+.5)*t.a-r.lon)*111200*np.cos(np.radians(r.lat))
    north=(t.f+(y+.5)*t.e-r.lat)*111200
    dist=np.hypot(east,north)
    assert np.isfinite(h).all() and dist[0,:].min()>10000 and dist[:,-1].min()>10000 and dist[:,0].min()>10000 and dist[-1,:].min()>10000
    sy,sx=np.gradient(gaussian_filter(h,(400/dy,400/dx)), -dy,dx)
    az=np.degrees(np.arctan2(east,north))%360
    for radius in [3000,6000,10000]:
        mask=dist<=radius
        G=np.c_[sx[mask],sy[mask]]
        val,vec=np.linalg.eigh(G.T@G)
        row=dict(p=r.p,radius=radius,nx=vec[0,1],ny=vec[1,1],ratio=val[1]/val[0])
        for k in range(16):
            m=mask&(dist>=radius/2)&(abs((az-k*22.5+180)%360-180)<=11.25)
            row[f'h{k}']=h[i-win[0][0],j-win[1][0]]-np.percentile(h[m],20)
        rows.append(row)
pd.DataFrame(rows).to_csv('ridge.csv',index=False)
