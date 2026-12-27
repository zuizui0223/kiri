from pathlib import Path
import sys,io,time,numpy as np,pandas as pd,requests
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
out=Path('result');out.mkdir(exist_ok=True)
task=sys.argv[1]
# Fixed site inventory. Check coordinates against the observation metadata.
s=pd.read_csv(io.StringIO("""station,area,lat,lon,elev
maido,Reunion,-21.079228401184082,55.383005142211914,2200
FMEE,Reunion,-20.8925,55.5286,20
FMEP,Reunion,-21.3333,55.4833,18
cluj,Apuseni,46.767799377441406,23.54006004333496,459
LRCL,Apuseni,46.7821,23.6758,316
LROD,Apuseni,47.0358,21.8958,142
LRSB,Apuseni,45.7893,24.0913,456
LRTM,Apuseni,46.4681,24.413,294
bucharest,CarpathianFront,44.34464645385742,26.011999130249023,77
LROP,CarpathianFront,44.5722,26.1022,95
LRBS,CarpathianFront,44.5,26.13,91
LRBV,CarpathianFront,45.7016,25.52,538
limassol,Troodos,34.676998138427734,33.03799819946289,10
LCPH,Troodos,34.7194,32.4847,12
LCLK,Troodos,34.8733,33.6172,2
LCRA,Troodos,34.5904,32.9879,23
juelich,Eifel,50.90800094604492,6.413000106811523,111
EDDK,Eifel,50.8661,7.1586,92
ETNG,Eifel,50.9638,6.0323,90
EBLG,Eifel,50.65,5.45,201
EDFH,Eifel,49.9475,7.2647,503
kappelrodeck,BlackForest,48.5972785949707,8.107903480529785,199
EDSB,BlackForest,48.7794,8.0805,124
LFST,BlackForest,48.5494,7.6403,154
EDDS,BlackForest,48.6892,9.2253,389
LFSB,BlackForest,47.6142,7.5103,270
payerne,Jura,46.81277847290039,6.9428346157073975,491
LSZB,Jura,46.9141,7.4972,510
LSGG,Jura,46.2475,6.1278,430
LSGC,Jura,47.0838,6.7928,1026
LSMP,Jura,46.8116,6.9424,446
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
def tile(item,side):
    t,(k,g)=item
    x,y=g.lon.min()-.1,g.lat.min()-.1
    xmax,ymax=g.lon.max()+.1,g.lat.max()+.1
    r=get('https://gibs.earthdata.nasa.gov/wms/epsg4326/best/wms.cgi',SERVICE='WMS',VERSION='1.1.1',REQUEST='GetMap',LAYERS='MODIS_Terra_CorrectedReflectance_TrueColor',STYLES='',SRS='EPSG:4326',BBOX=f'{x},{y},{xmax},{ymax}',WIDTH=side,HEIGHT=side,FORMAT='image/png',TIME=str(t.date()),TRANSPARENT='TRUE')
    im=np.array(Image.open(io.BytesIO(r.content)).convert('RGBA'))
    rows=[]
    for row in g.itertuples():
        i=int(side*(ymax-row.lat)/(ymax-y));j=int(side*(row.lon-x)/(xmax-x))
        v=im[i-1:i+2,j-1:j+2]
        rows.append([row.station,t,np.median(v[:,:,:3]) if v[:,:,3].min()>0 else np.nan])
    return rows
def sat(item):
    for side in (768,768,769,767):
        try:return tile(item,side)
        except Exception:
            time.sleep(1)
    return [[st,item[0],np.nan] for st in item[1][1].station]
if task=='satellite':
    with ThreadPoolExecutor(4) as ex:
        df=pd.DataFrame(sum(ex.map(sat,[(t,g) for t in times for g in s.groupby('area')]),[]),columns=['station','utc','bright'])
    print(df.bright.describe());df.to_csv(out/'sat.csv',index=False)
if task.isdigit():
    s=s.merge(pd.read_csv('dem/terrain.csv'),on='station')
    import xarray as xr,time
    from concurrent.futures import ThreadPoolExecutor

    ds=xr.open_zarr("gs://gcp-public-data-arco-era5/ar/model-level-1h-0p25deg.zarr-v1",chunks=None,storage_options={"token":"anon"})
    ds=ds.sel(latitude=slice(54,-23) if ds.latitude[0]>ds.latitude[-1] else slice(-23,54),longitude=slice(3,58))
    ii=np.abs(ds.latitude.values[:,None]-s.lat.to_numpy()).argmin(0)
    jj=np.abs(ds.longitude.values[:,None]-(s.lon.to_numpy()%360)).argmin(0)
    k=np.arange(len(s));e=s.elev.to_numpy()
    lat=s.lat.to_numpy()
    lon=s.lon.to_numpy()
    yy=ds.latitude.values
    xx=ds.longitude.values
    def nearest(y,x):
        return np.abs(yy[:,None]-y).argmin(0),np.abs(xx[:,None]-x).argmin(0)
    edge=s[[f'edge{b}' for b in range(16)]].to_numpy()
    top=s[[f'top{b}' for b in range(16)]].to_numpy()
    def one(t):
        def get(v):
            for a in range(5):
                try:return ds[v].sel(time=t.floor("h").to_datetime64(),hybrid=np.arange(88,138)).transpose("hybrid","latitude","longitude").values[::-1]
                except Exception:
                    if a==4:raise
                    time.sleep(2+a)
        Z=get('geopotential')/9.80665
        T=get('temperature')
        Q=get('specific_humidity')
        U=get('u_component_of_wind')
        V=get('v_component_of_wind')
        i,j=ii,jj
        zl=Z[:,i,j];assert np.all(np.diff(zl,axis=0)>0)
        # Wind at a level at/above the terrain, or 200 m above the model surface.
        level=np.abs(zl-np.maximum(e,zl[0]+200)).argmin(0)
        u=U[level,i,j];v=V[level,i,j];spd=np.hypot(u,v);den=np.maximum(spd,.5)
        direction=(np.around(np.arctan2(-u,-v)*8/np.pi).astype(int)%16)
        h0=edge[k,direction];ht=top[k,direction]
        # 25 km upstream sample: resolvable by ERA5, with an independent local DEM rise.
        yi,xi=nearest(lat-25*v/den/111,lon-25*u/den/(111*np.cos(np.deg2rad(lat))))
        zu=Z[:,yi,xi];tu=T[:,yi,xi];qu=Q[:,yi,xi]
        zref=np.maximum(zu[0]+100,h0+100)
        a=np.abs(zu-zref).argmin(0);z0=zu[a,k];temp=tu[a,k];q=qu[a,k]
        # Standard-atmosphere pressure approximation; LCL via dewpoint depression.
        pr=1013.25*np.maximum(1-z0/44330,.01)**5.255
        vapor=np.maximum(q*pr/(.622+.378*q),.01)
        log=np.log(vapor/6.112);td=243.5*log/(17.67-log)+273.15
        lcl=z0+125*np.maximum(temp-td,0)

        z=zl.astype(float)
        temp=T[:,ii,jj].astype(float)
        q=Q[:,ii,jj].astype(float)
        j=np.abs(z-e).argmin(0)
        tc=temp[j,k]-273.15
        pressure=1013.25*(1-z[j,k]/44330)**5.255
        es=6.112*np.exp(17.67*tc/(tc+243.5))
        vapor=q[j,k]*pressure/(.622+.378*q[j,k])
        rh=np.clip(vapor/es,0,1)

        c=get('fraction_of_cloud_cover')[:,ii,jj].clip(0,1)
        l=get('specific_cloud_liquid_water_content')[:,ii,jj]
        u=U[:,ii,jj]
        v=V[:,ii,jj]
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

        d.update(up_lcl_gap=e-lcl,up_saturated=(e>=lcl).astype(int),rh=rh,rise=e-edge[k,b],barrier=top[k,b]-e)
        dt=np.where(z[2:]-z[0]<=3000,temp[2:]-temp[:-2],-np.inf)
        j=dt.argmax(0)
        strength=dt[j,k]
        valid=strength>=.3
        low=z[j,k]-e
        high=z[j+2,k]-e
        d.update(inv=valid.astype(int),below_inv=valid&(low>0),above_inv=valid&(high<0),near_inv=np.where(valid,np.exp(-np.maximum.reduce([low,-high,np.zeros_like(e)])/250),0),strength=np.where(valid,strength,0))
        print(t)
        return pd.DataFrame(d)
    with ThreadPoolExecutor(1) as ex:
        pd.concat(ex.map(one,times[int(task)::12])).to_csv(out/f'era{task}.csv',index=False)
