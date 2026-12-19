from crest_obs import *
import io,zipfile,re
root='https://opendata.dwd.de/climate_environment/CDC/observations_germany/climate/hourly/visibility/historical/'
def de():
 download(root,Path('dwd.html'))
 download(root+'VV_Stundenwerte_Beschreibung_Stationen.txt',Path('dwd.txt'))
 files=re.findall('href="(stundenwerte_VV_.*?zip)"',Path('dwd.html').read_text())
 rows=[]
 for line in Path('dwd.txt').read_text(encoding='latin1').splitlines()[2:]:
    if not line.strip():continue
    k,begin,end,z,lat,lon,name=line.split(maxsplit=6)
    choices=[f for f in files if f.split('_')[2]==k and f.split('_')[3]<='20240101' and f.split('_')[4]>='20241231']
    if float(z)>=700 and choices and 45<=float(lat)<=52:
        rows.append(dict(id='DE'+k,lat=float(lat),lon=float(lon),z=float(z),name=name[:41].strip(),file=choices[0]))
 return pd.DataFrame(rows)
def fetch(row):
 p=Path('obs/'+row.file)
 download(root+row.file,p)
 with zipfile.ZipFile(p) as ar:
    f=next(k for k in ar.namelist() if k.startswith('produkt'))
    a=pd.read_csv(io.BytesIO(ar.read(f)),sep=';',skipinitialspace=True,encoding='latin1')
    print(row.id,list(a)[:6],flush=True)
    a.columns=a.columns.str.strip()
    a=a[a.MESS_DATUM.between(2024010100,2024123123)&(a.MESS_DATUM%100).isin([0,6,12,18])]
    a=a[a.V_VV>=0]
    pd.DataFrame(dict(DATE=pd.to_datetime(a.MESS_DATUM.astype(str),format='%Y%m%d%H'),vis=a.V_VV)).to_csv('vis/'+row.id+'.csv',index=False)
if __name__=='__main__':
 print(de(),flush=True)
 with cf.ThreadPoolExecutor(6) as pool:list(pool.map(fetch,de().itertuples()))
