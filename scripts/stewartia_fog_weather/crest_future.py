from crest_obs import *
import zipfile,io
def get25(k):
 if k.startswith('DE'):
    p=next(Path('obs').glob('stundenwerte_VV_'+k[2:]+'_*zip'))
    with zipfile.ZipFile(p) as ar:
        f=next(k for k in ar.namelist() if k.startswith('produkt'))
        v=pd.read_csv(io.BytesIO(ar.read(f)),sep=';',skipinitialspace=True,encoding='latin1')
    v.columns=v.columns.str.strip()
    a=v[v.MESS_DATUM.between(2025010100,2025123123)&(v.MESS_DATUM%100).isin([0,6,12,18])&(v.V_VV>=0)]
    d=pd.Series(a.V_VV.values,index=pd.to_datetime(a.MESS_DATUM.astype(str),format='%Y%m%d%H'))
 else:
    p=Path('nextobs/'+k+'.csv')
    try:download('https://noaa-global-hourly-pds.s3.amazonaws.com/2025/'+p.name,p)
    except Exception as e:print(k,e);return
    a=pd.read_csv(p,usecols=['VIS','DATE'])
    vis=a.VIS.str.split(',').str
    t=pd.to_datetime(a.DATE)
    v=pd.to_numeric(vis[0],errors='coerce')
    ok=vis[1].isin(['0','1','4','5','9'])&v.between(0,999998)&t.dt.hour.isin([0,6,12,18])&(t.dt.minute==0)
    d=v[ok].groupby(t[ok]).median()
 bins=(d<1000).groupby([d.index.month,d.index.hour]).mean()
 return [k,len(d),len(bins),bins.mean() if len(bins)>=36 and len(d)>=600 else np.nan]
a=pd.read_csv('crest_sites.csv',dtype={'id':str}).query("valid and type=='summit'")
Path('nextobs').mkdir(exist_ok=True)
with cf.ThreadPoolExecutor(4) as pool:rows=list(pool.map(get25,a.id))
pd.DataFrame([v for v in rows if v],columns=['id','reports','cells','future']).to_csv('crest_future.csv',index=False)
