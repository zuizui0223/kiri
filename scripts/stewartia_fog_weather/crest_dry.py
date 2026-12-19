from crest_dwd import *
from crest_era import times
root='https://opendata.dwd.de/climate_environment/CDC/observations_germany/climate/hourly/precipitation/historical/'
download(root,Path('rain.html'))
files=re.findall('href="(stundenwerte_.*?zip)"',Path('rain.html').read_text())
a=pd.read_csv('crest_sites.csv',dtype={'id':str})
def calc(r):
 opts=[f for f in files if f.split('_')[2]==r.id[2:] and f.split('_')[3]<='20240101' and f.split('_')[4]>='20241231']
 if not opts:return
 p=Path('obs/'+opts[0]);download(root+p.name,p)
 with zipfile.ZipFile(p) as ar:
    f=next(k for k in ar.namelist() if k.startswith('produkt'))
    v=pd.read_csv(io.BytesIO(ar.read(f)),sep=';',skipinitialspace=True,encoding='latin1')
 v.columns=v.columns.str.strip()
 print(p,v.columns,flush=True)
 v=v[(v.R1==0)&(v.RS_IND==0)]
 v['DATE']=pd.to_datetime(v.MESS_DATUM.astype(str),format='%Y%m%d%H')
 b=pd.read_csv('vis/'+r.id+'.csv',parse_dates=['DATE']).merge(v[['DATE']],on='DATE',validate='1:1')
 b.to_csv("vis/dry_"+r.id+".csv",index=False)
 b=b[~b.DATE.dt.normalize().isin([t.normalize() for t in times])]
 q=(b.vis<1000).groupby([b.DATE.dt.month,b.DATE.dt.hour]).mean()
 return [r.id,len(b),len(q),q.mean()]
with cf.ThreadPoolExecutor(6) as pool:
 z=list(pool.map(calc,a[a.valid&a.id.str.startswith('DE')].itertuples()))
pd.DataFrame([v for v in z if v],columns=['id','hours','bins','dry']).to_csv('crest_dry.csv',index=False)
