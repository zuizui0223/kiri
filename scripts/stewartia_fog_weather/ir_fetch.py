from paired_goes import *
import h5py,numpy as np,io,hashlib
def run(args):
 slot,product=args
 t=pd.Timestamp(slot);name=t.strftime('%Y%j%H')
 f=Path('thermal/'+product+name+'.npz')
 if f.exists():return
 prefix=product+'/'+t.strftime('%Y/%j/%H/')+('OR_ABI-L2-CMIPC-M6C13' if product.endswith('CMIPC') else '')
 for trial in range(3):
    try:
        key=ET.fromstring(get(root+'?list-type=2&prefix=ABI-L2-'+prefix+'&max-keys=1',30)).findtext('.//{*}Key')
        assert '_s'+name+'01' in key,key
        b=get(root+key,70)
        with h5py.File(io.BytesIO(b)) as h:
            v='HT' if 'HT' in h else 'CMI'
            if not Path('thermal/'+v+'.log').exists():
                Path('thermal/'+v+'.log').write_text(str(list(h))+str(dict(h[v].attrs))+str(dict(h['DQF'].attrs))+str(dict(h['goes_imager_projection'].attrs)))
            def read(k):
                a=h[k];r=a[:].astype(float)
                r[r==a.attrs.get('_FillValue',-99999)]=np.nan
                return r*a.attrs.get('scale_factor',1)+a.attrs.get('add_offset',0)
            x,y=read('x'),read('y')
            import pyproj
            p=pyproj.Proj(proj='geos',lon_0=-75,h=35786023,sweep='x',ellps='GRS80')
            d=df[df.slot==slot]
            xx,yy=p(d.lon.values,d.lat.values)
            i=np.abs(y[:,None]-yy/35786023).argmin(0);j=np.abs(x[:,None]-xx/35786023).argmin(0)
            assert min(i.min(),j.min(),len(y)-i.max(),len(x)-j.max())>3
            win=lambda a:np.stack([a[k-2:k+3,l-2:l+3] for k,l in zip(i,j)])
            np.savez_compressed(f,s=d.STATION.to_numpy(str),v=win(read(v)),q=win(h['DQF'][:]),key=key,start=h.attrs['time_coverage_start'],end=h.attrs['time_coverage_end'],sha=hashlib.sha256(b).hexdigest())
        return
    except Exception as e:
        if trial==2:print(name,product,e,flush=True)
        time.sleep(6)
if __name__=='__main__':
 Path('thermal').mkdir(exist_ok=True)
 with cf.ThreadPoolExecutor(8) as pool:list(pool.map(run,[(s,k) for s in df.slot.unique() for k in ['ACHAC','CMIPC']]))
