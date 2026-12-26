from pathlib import Path
import sys,numpy as np,pandas as pd
from scipy.spatial import cKDTree
def sites():
    q=np.load("p/px.npz")
    i,j,z=q["i"].astype(int),q["j"].astype(int),q["z"]
    lat,lon=46-(i+.5)*.005,122+(j+.5)*.005
    dem=np.zeros((4400,5000),np.float32);dem[i,j]=z
    loc=pd.read_csv("obs/sites.csv")
    dist,idx=cKDTree(np.c_[lat,lon*.82]).query(np.c_[loc.lat,loc.lon*.82])
    loc["px"]=idx;loc["km"]=dist*111
    loc=loc[loc.km<=2].copy()
    loc["panel"]="airport"
    loc["area"]=loc.lat.floordiv(2).astype(int).astype(str)+"_"+loc.lon.floordiv(2).astype(int).astype(str)
    areas={"Daisetsu":(43.66,142.87),"Hakkoda":(40.65,140.88),"Iwate":(39.85,141),"Zao":(38.14,140.44),"Bandai":(37.6,140.07),"Nikko":(36.78,139.5),"Tateyama":(36.58,137.62),"Yatsugatake":(35.98,138.37),"Fuji":(35.36,138.73),"Tanzawa":(35.47,139.16),"Kii":(34.15,135.94),"Daisen":(35.37,133.55),"Ishizuchi":(33.77,133.12),"Kuju":(33.09,131.23),"Kirishima":(31.93,130.86),"Yakushima":(30.34,130.51)}
    rows=[]
    for area,(y,x) in areas.items():
        k=np.where((np.hypot((lat-y)*111,(lon-x)*111*np.cos(np.deg2rad(y)))<14)&(z>=200)&(i%6==2)&(j%6==2))[0]
        for a in k:rows.append(dict(station=f"p{a}",area=area,lat=lat[a],lon=lon[a],elev=z[a],px=a,km=0,panel="slope"))
    s=pd.concat([loc,pd.DataFrame(rows)],ignore_index=True)
    assert not s.station.duplicated().any()
    s["ground"]=z[s.px]
    for b,angle in enumerate(np.arange(16)*np.pi/8):
        off=np.arange(.5,10.1,.5)[:,None]
        yy=np.rint(i[s.px]-off*np.cos(angle)/.555).astype(int)
        xx=np.rint(j[s.px]+off*np.sin(angle)/(.555*np.cos(np.deg2rad(lat[s.px])))).astype(int)
        h=dem[yy.clip(0,4399),xx.clip(0,4999)]
        s[f"edge{b}"]=h[-4:].mean(0);s[f"top{b}"]=h.max(0)
    return s,len(z)

def sat(month):
    s,n=sites(); path=Path("raw")
    m=np.load(path/f"m_{month}.npz")
    a=np.zeros((len(m["t"]),len(s)),np.uint8);h=a.copy()
    for num,ix in enumerate(np.array_split(np.arange(n),10)):
        k=np.flatnonzero(s.px.between(ix[0],ix[-1]))
        sel=s.px.to_numpy()[k]-ix[0]
        with np.load(path/f"c{num}_{month}.npz") as f:
            a[:,k]=f["a"][:,sel];h[:,k]=np.unpackbits(f["h"],axis=1)[:,sel]
    take=m["s"]==9
    print("excluded H8",int((~take).sum()))
    np.savez_compressed(f"result/sat_{month}.npz",a=a[take],h=h[take],t=m["t"][take],station=s.station.to_numpy(str))
    if month=="2024-05":s.to_csv("result/grid.csv",index=False)
    print(month,a.shape,h.mean())

def era(month,part):
    import xarray as xr,time
    from concurrent.futures import ThreadPoolExecutor
    s,n=sites()
    ds=xr.open_zarr("gs://gcp-public-data-arco-era5/ar/model-level-1h-0p25deg.zarr-v1",chunks=None,storage_options={"token":"anon"})
    ii=np.abs(ds.latitude.values[:,None]-s.lat.to_numpy()).argmin(0)
    jj=np.abs(ds.longitude.values[:,None]-s.lon.to_numpy()).argmin(0)
    k=np.arange(len(s));e=s.elev.to_numpy()
    edge=s[[f"edge{b}" for b in range(16)]].to_numpy()
    top=s[[f"top{b}" for b in range(16)]].to_numpy()
    def one(t):
        def get(v):
            for a in range(5):
                try:return ds[v].sel(time=t.floor("h").to_datetime64(),hybrid=np.arange(88,138)).transpose("hybrid","latitude","longitude").values[:,ii,jj].astype(float)[::-1]
                except Exception:
                    if a==4:raise
                    time.sleep(2+a)
        z=get("geopotential")/9.80665
        c=get("fraction_of_cloud_cover").clip(0,1)
        l=get("specific_cloud_liquid_water_content")
        u=get("u_component_of_wind");v=get("v_component_of_wind")
        assert np.all(np.diff(z,axis=0)>0)
        rel=z-e
        b=(np.around(np.arctan2(-u[0],-v[0])*8/np.pi).astype(int)%16)
        cb=np.where((c>=.1)&(l>1e-6),z,np.inf).min(0)
        d=dict(utc=t,station=s.station,cb=np.minimum(cb-e,6000),contact=np.exp(-abs(cb-e)/200),no_base=~np.isfinite(cb),
          speed=np.hypot(u[0],v[0]),rise=e-edge[k,b],barrier=top[k,b]-e,
          zerr=z[0]-e,base_grid=np.minimum(cb-z[0],6000))
        for lo,hi,label in [(-5000,0,"under"),(0,250,"near"),(250,1000,"lower"),(1000,2000,"middle"),(2000,4000,"above"),(4000,20000,"upper")]:
            mask=(rel>=lo)&(rel<hi)
            d[label]=np.where(mask,c,0).max(0)
            d["water_"+label]=np.where(mask,l,0).max(0)*1000
        return pd.DataFrame(d)
    t0=pd.Timestamp(month+"-01")
    times=[t+pd.Timedelta(minutes=m) for t in pd.date_range(t0,t0+pd.offsets.MonthBegin(1),inclusive="left",freq="2D") for m in [90,180,360,1380]]
    with ThreadPoolExecutor(3) as ex:
        d=pd.concat(ex.map(one,times[part::2]),ignore_index=True)
    d.to_csv(f"result/era_{month}_{part}.csv.gz",index=False)
    print(month,part,len(d))
Path("result").mkdir(exist_ok=True)
if sys.argv[1]=="sat":sat(sys.argv[2])
else:era(sys.argv[2],int(sys.argv[3]))
