from crest_dwd import de
from crest_obs import *
import rasterio
def sites():
 a=candidates().rename(columns={'LAT':'lat','LON':'lon','ELEV(M)':'z','STATION NAME':'name'})
 a=pd.concat([a[['lat','lon','z','id','name']],de().drop(columns='file')],ignore_index=True)
 return a
def tiles(c):
 x,y=c
 name=f'Copernicus_DSM_COG_30_N{x:02d}_00_E{y:03d}_00_DEM'
 p=Path('dem/'+name+'.tif')
 try:download('https://copernicus-dem-90m.s3.amazonaws.com/'+name+'/'+p.name,p)
 except Exception as e:print(e,flush=True)
 return p
def grid(lat,lon):
 r=np.arange(250,3250,250)[None,:];theta=np.deg2rad(np.arange(0,360,5))[:,None]
 return np.r_[lat,(lat+r*np.sin(theta)/111200).flatten()],np.r_[lon,(lon+r*np.cos(theta)/111200/np.cos(np.deg2rad(lat))).flatten()]
def build():
 a=sites()
 a=a[a.id.map(lambda s:Path('vis/'+s+'.csv').exists() and len(pd.read_csv('vis/'+s+'.csv'))>=300)|a.id.str.startswith('DE')]
 coords={s.id:grid(s.lat,s.lon) for s in a.itertuples()}
 codes=lambda x,y:np.floor(x).astype(int)*1000+np.floor(y).astype(int)
 keys=set(int(k) for x,y in coords.values() for k in codes(x,y))
 Path('dem').mkdir(exist_ok=True)
 with cf.ThreadPoolExecutor(7) as pool:paths=dict(zip(sorted(keys),pool.map(tiles,[divmod(k,1000) for k in sorted(keys)])))
 rows=[]
 for k,(x,y) in coords.items():
    z=np.full(len(x),np.nan)
    for key in np.unique(codes(x,y)):
        if not paths[key].exists():continue
        mask=codes(x,y)==key
        with rasterio.open(paths[key]) as f:
            r,c=f.index(y[mask][0],x[mask][0])
            rr,cc=rasterio.transform.rowcol(f.transform,y[mask],x[mask])
            z[mask]=f.read(1)[np.clip(rr,0,f.height-1),np.clip(cc,0,f.width-1)]
    mat=z[1:].reshape(72,12)
    rows.append([k,z[0],mat[:,:4].mean(),mat.mean(),np.ptp(mat),np.quantile(mat,.95)])
 a.merge(pd.DataFrame(rows,columns='id dem avg1 avg3 relief p95'.split())).to_csv('crest_terrain.csv',index=False)
if __name__=='__main__':build()
