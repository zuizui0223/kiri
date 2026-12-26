from pathlib import Path
import re,sys,time,requests,numpy as np,pandas as pd,h5py,fsspec
from concurrent.futures import ProcessPoolExecutor
def nav(lat, lon, z):
    """0-based fractional full-disk 2 km row / column seen for a point at height z (m)."""
    a, o = np.radians(lat), np.radians(lon - 140.7); q = (6356.7523 / 6378.137) ** 2; c = np.arctan(q * np.tan(a)); rl = 6356.7523 / np.sqrt(1 - (1 - q) * np.cos(c) ** 2) + z / 1000
    r1, r2, r3 = 42164 - rl * np.cos(c) * np.cos(o), -rl * np.cos(c) * np.sin(o), rl * np.sin(c); rn = np.sqrt(r1 ** 2 + r2 ** 2 + r3 ** 2); k = 20466275 / 2 ** 16
    return 2749.5 + np.degrees(np.arcsin(-r3 / rn)) * k, 2749.5 + np.degrees(np.arctan(-r2 / r1)) * k



g=pd.read_csv("pred/grid.csv").query("panel=='slope'")
cent=g.groupby("area")[["lat","lon"]].mean()
dy,dx=np.mgrid[-30:31,-30:31]
lat=cent.lat.values[:,None,None]-2*dy/111.2
lon=cent.lon.values[:,None,None]+2*dx/(111.2*np.cos(np.deg2rad(cent.lat.values[:,None,None])))
i,j=[np.rint(v).astype(int) for v in nav(lat,lon,1500)]
def read(fs,url,key):
    with fs.open(url,block_size=524288) as fh,h5py.File(fh) as ds:
        v=ds[key]
        assert v.shape==(5500,5500)
        return v[i.min():i.max()+1,j.min():j.max()+1][i-i.min(),j-j.min()]
def one(t):
    B="https://noaa-himawari9.s3.amazonaws.com"
    for attempt in range(3):
        try:
            r=requests.get(f"{B}/?list-type=2&prefix=AHI-L2-FLDK-Clouds/{t:%Y/%m/%d/%H%M}/",timeout=30)
            r.raise_for_status()
            ks=re.findall(r"<Key>([^<]+)</Key>",r.text)
            fs=fsspec.filesystem("http",client_kwargs={"trust_env":True})
            def fetch(code,key):
                return read(fs,B+"/"+next(x for x in ks if "AHI-"+code+"_" in x),key)
            h=fetch("CHGT","CldTopHght")
            m=fetch("CMSK","CloudMask")
            # clear=0, cloud top up to 4 km=1, upper=2, missing=3
            a=np.full(i.shape,3,np.uint8)
            a[(m==0)|(m==1)]=0
            cloud=(m>=2)&(m<=3)&(h>=-300)&(h<=20000)
            a[cloud]=1+(h[cloud]>4000).astype(int)
            return a
        except StopIteration:break
        except Exception as e:
            if attempt==2: print(t,str(e)[:100],flush=True)
            time.sleep(2)
    return np.full(i.shape,3,np.uint8)
if __name__=="__main__":
    month=sys.argv[1]
    dates=[pd.Timestamp(f"{month}-{d:02} 01:30")+pd.Timedelta(minutes=m) for d in (1,7,11,17,21,27) for m in range(-60,61,10) if m]
    with ProcessPoolExecutor(3) as ex:
        frames=np.stack(list(ex.map(one,dates)))
    n=int((frames<3).any((1,2,3)).sum())
    print(month,n,frames.shape,np.bincount(frames.ravel()))
    assert n>=12 if month.endswith('-10') else n>=48
    Path("out").mkdir(exist_ok=True)
    np.savez_compressed(f"out/h9_{month}.npz",a=frames,t=np.array(dates,dtype="datetime64[m]"),areas=cent.index.to_numpy(str))
