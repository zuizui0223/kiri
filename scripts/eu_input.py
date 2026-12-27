from pathlib import Path
import sys,io,time,numpy as np,pandas as pd,requests
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
out=Path('result');out.mkdir(exist_ok=True)
task=sys.argv[1]
# Fixed site inventory. Check coordinates against the observation metadata.
s=pd.read_csv(io.StringIO("""station,area,lat,lon,elev
schneefernerhaus,Alps,47.41699981689453,10.97700023651123,2653
munich,Alps,48.14799880981445,11.572999954223633,538
LOWI,Alps,47.2602,11.344,581
EDDM,Alps,48.3583,11.8092,448
EDMO,Alps,48.0814,11.2831,593
EDNY,Alps,47.6713,9.5115,417
granada,Betic,37.16400146484375,-3.6050000190734863,680
LEGR,Betic,37.1897,-3.7894,567
LEMG,Betic,36.6769,-4.4906,16
LEAM,Betic,36.8439,-2.3701,21
laquila,Central,42.38316345214844,13.31490707397461,683
LIBP,Central,42.4372,14.1872,15
LIRA,Central,41.8078,12.5846,130
LIRF,Central,41.8003,12.2389,4
LIRH,Central,41.645,13.2994,193
potenza,South,40.60100173950195,15.723999977111816,760
LIBD,South,41.1381,16.765,54
LIBG,South,40.5172,17.3997,66
LIRN,South,40.8848,14.2917,90
LIBA,South,41.5381,15.7139,60
"""))
times=[pd.Timestamp(y,m,d,10) for y in [2024,2025] for m in range(5,11) for d in [3,10,17,24]]
def get(url,**params):
    for j in range(3):
        try:
            r=requests.get(url,params=params,timeout=45);r.raise_for_status();return r
        except Exception:
            if j==2:raise
            time.sleep(2+j)
def metar(month):
    t=pd.Timestamp(month);end=t+pd.offsets.MonthBegin(1)
    params=dict(station=list(s.station[s.station.str.isupper()]),data=['metar']+['sky'+k+str(j) for j in range(1,5) for k in 'cl'],year1=t.year,month1=t.month,day1=1,year2=end.year,month2=end.month,day2=1,tz='Etc/UTC',format='onlycomma',latlon='yes',elev='yes',missing='M',direct='no',report_type=3)
    r=get('https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py',**params)
    a=pd.read_csv(io.StringIO(r.text),comment='#',low_memory=False)
    a['time']=pd.to_datetime(a.valid)
    a['utc']=a.time.dt.round('h')
    a['gap']=(a.time-a.utc).abs().dt.total_seconds()/60
    a=a[a.utc.isin(times)&(a.gap<=30)].copy()
    valid=a.metar.str.contains(r'\b(CAVOK|SKC|CLR|NSC|NCD)\b',na=False)
    low=pd.Series(False,index=a.index)
    for j in '1234':
        c=a['skyc'+j];z=pd.to_numeric(a['skyl'+j],errors='coerce')*.3048
        valid |= c.isin(['SKC','CLR','NSC','NCD'])|(c.isin(['FEW','SCT','BKN','OVC'])&z.notna())
        low |= c.isin(['SCT','BKN','OVC'])&z.between(0,2000)
    a['truth']=low.astype(int)
    return a[valid].sort_values('gap').drop_duplicates(['station','utc'])[['station','utc','truth','gap','lat','lon']]
if task=='metar':
    df=pd.concat([metar(t.replace(day=1)) for t in times[::4]])
    print(df.groupby('station').agg({'truth':'size','lat':'first','lon':'first'}))
    df.to_csv(out/'airport.csv',index=False)
if task=='lidar':
    import netCDF4 as nc
    def index(k):
        fs=get('https://cloudnet.fmi.fi/api/files',product='classification',site=k,dateFrom='2024-05-01',dateTo='2025-10-31').json()
        return [(k,pd.Timestamp(f['measurementDate'])+pd.Timedelta(hours=10),f['downloadUrl']) for f in fs if pd.Timestamp(f['measurementDate'])+pd.Timedelta(hours=10) in times]
    def download(item):
        try:return (*item,get(item[2]).content)
        except Exception:return (*item,None)
    rows=[]
    with ThreadPoolExecutor(4) as ex:
        files=sum(ex.map(index,s.station[s.station.str.islower()]),[])
        for k,t,url,b in ex.map(download,files):
            if b is None: continue
            with nc.Dataset('c',memory=b) as a:
                if 'cloud_base_height_agl' not in a.variables:continue
                med=lambda v:float(np.ma.median(a[v][:]))
                h=a['height'][:]-med('altitude')
                use=np.abs(a['time'][:]-10)<=.5
                if use.sum()<10:continue
                cb=a['cloud_base_height_agl'][:][use].filled(np.nan)
                cl=a['target_classification'][:][use][:,(h>=0)&(h<=2000)].astype(float).filled(np.nan)
                # For missing bases require explicit clear or aerosol/insect classifications.
                clear=np.isin(cl,[0,8,9,10]).all(1)
                valid=(np.isfinite(cb)&(cb>=0))|clear
                if valid.mean()<.75:continue
                frac=np.mean((cb[valid]>=0)&(cb[valid]<=2000))
                rows.append([k,t,int(frac>=3/8),frac,med('latitude'),med('longitude'),med('altitude'),url])
    df=pd.DataFrame(rows,columns='station utc truth fraction lat lon elev url'.split())
    print(df.groupby('station').agg({'truth':'size','lat':'first','lon':'first','elev':'first'}))
    df.to_csv(out/'lidar.csv',index=False)

def terrain(r):
    angles=np.arange(16)*np.pi/8
    d=np.arange(.5,10.1,.5)[:,None]
    lat=r.lat+d*np.cos(angles)/111
    lon=r.lon+d*np.sin(angles)/(111*np.cos(np.deg2rad(r.lat)))
    x=(lon+180)/360*2048
    y=(1-np.arcsinh(np.tan(np.deg2rad(lat)))/np.pi)/2*2048
    z=np.zeros_like(x)
    for i,j in set(zip(x.astype(int).flat,y.astype(int).flat)):
        sel=(x.astype(int)==i)&(y.astype(int)==j)
        img=np.array(Image.open(io.BytesIO(get(f'https://s3.amazonaws.com/elevation-tiles-prod/terrarium/11/{i}/{j}.png').content)),float)
        rgb=img[((y[sel]-j)*256).astype(int),((x[sel]-i)*256).astype(int)]
        z[sel]=rgb[:,0]*256+rgb[:,1]+rgb[:,2]/256-32768
    return [r.station,*z[-4:].mean(0),*z.max(0)]
if task=='dem':
    s.to_csv(out/'sites.csv',index=False)
    with ThreadPoolExecutor(5) as ex:
        pd.DataFrame(ex.map(terrain,s.itertuples()),columns=['station']+[f'{k}{i}' for k in ['edge','top'] for i in range(16)]).to_csv(out/'terrain.csv',index=False)
def sat(item):
    t,(k,g)=item
    x,y=g.lon.min()-.1,g.lat.min()-.1
    xmax,ymax=g.lon.max()+.1,g.lat.max()+.1
    r=get('https://gibs.earthdata.nasa.gov/wms/epsg4326/best/wms.cgi',SERVICE='WMS',VERSION='1.1.1',REQUEST='GetMap',LAYERS='MODIS_Terra_CorrectedReflectance_TrueColor',STYLES='',SRS='EPSG:4326',BBOX=f'{x},{y},{xmax},{ymax}',WIDTH=768,HEIGHT=768,FORMAT='image/png',TIME=str(t.date()),TRANSPARENT='TRUE')
    im=np.array(Image.open(io.BytesIO(r.content)).convert('RGBA'))
    rows=[]
    for row in g.itertuples():
        i=int(768*(ymax-row.lat)/(ymax-y));j=int(768*(row.lon-x)/(xmax-x))
        v=im[i-1:i+2,j-1:j+2]
        rows.append([row.station,t,np.median(v[:,:,:3]) if v[:,:,3].min()>0 else np.nan])
    return rows
if task=='satellite':
    with ThreadPoolExecutor(4) as ex:
        df=pd.DataFrame(sum(ex.map(sat,[(t,g) for t in times for g in s.groupby('area')]),[]),columns=['station','utc','bright'])
    print(df.bright.describe());df.to_csv(out/'sat.csv',index=False)
if task.isdigit():
    import xarray as xr,time
    from concurrent.futures import ThreadPoolExecutor

    ds=xr.open_zarr("gs://gcp-public-data-arco-era5/ar/model-level-1h-0p25deg.zarr-v1",chunks=None,storage_options={"token":"anon"})
    ii=np.abs(ds.latitude.values[:,None]-s.lat.to_numpy()).argmin(0)
    jj=np.abs(ds.longitude.values[:,None]-(s.lon.to_numpy()%360)).argmin(0)
    k=np.arange(len(s));e=s.elev.to_numpy()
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
          speed=np.hypot(u[0],v[0]),bin=b,
          zerr=z[0]-e,base_grid=np.minimum(cb-z[0],6000))
        for lo,hi,label in [(-5000,0,"under"),(0,250,"near"),(250,1000,"lower"),(1000,2000,"middle"),(2000,4000,"above"),(4000,20000,"upper")]:
            mask=(rel>=lo)&(rel<hi)
            d[label]=np.where(mask,c,0).max(0)
            d["water_"+label]=np.where(mask,l,0).max(0)*1000

        temp=get("temperature")-273.15
        q=get("specific_humidity")
        omega=get("vertical_velocity")
        pressure=1013.25*(1-z/44330)**5.255
        rh=np.clip(q*pressure/(.622+.378*q)/(6.112*np.exp(17.67*temp/(temp+243.5))),0,1.1)
        mask=(rel>=0)&(rel<2000)
        d.update(low_lwc=np.nanmax(np.where(mask,l*1000,np.nan),0),low_rh=np.nanmax(np.where(mask,rh,np.nan),0),low_omega=np.nanmean(np.where(mask,omega,np.nan),0))
        dt=np.where(z[2:]-z[0]<=3000,temp[2:]-temp[:-2],-np.inf)
        j=dt.argmax(0)
        strength=dt[j,k]
        valid=strength>=.3
        low=z[j,k]-e
        high=z[j+2,k]-e
        d.update(inv=valid.astype(int),below=valid&(low>0),above_inv=valid&(high<0),near_inv=np.where(valid,np.exp(-np.maximum.reduce([low,-high,np.zeros_like(e)])/250),0),strength=np.where(valid,strength,0))
        print(t)
        return pd.DataFrame(d)
    with ThreadPoolExecutor(2) as ex:
        pd.concat(ex.map(one,times[int(task)::6])).to_csv(out/f'era{task}.csv',index=False)
