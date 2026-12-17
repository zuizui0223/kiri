from pathlib import Path
import subprocess,concurrent.futures,datetime
from PIL import Image
root='https://gibs.earthdata.nasa.gov/'
folder=Path('modis_north')
# days 3, 10, 17, 27 avoid the February Terra gap
jobs=[(p,d,f'2016-{m:02}-{day:02}') for day in [10,27,3,17] for m in range(1,13) for p in ['Terra','Aqua'] for d in ['Day','Night']]
def path(job):return folder/('_'.join(job)+'.png')
def fetch(job):
 p,d,date=job
 f=path(job)
 if f.is_file():return True
 u=root+'wms/epsg4326/best/wms.cgi?SERVICE=WMS&REQUEST=GetMap&VERSION=1.1.1&LAYERS=MODIS_'+p+'_Cloud_Top_Height_'+d+'&STYLES=&FORMAT=image/png&TRANSPARENT=TRUE&SRS=EPSG:4326&BBOX=141,42,144,45&WIDTH=150&HEIGHT=150&TIME='+date
 tmp=f.with_suffix('.tmp')
 r=subprocess.run(['curl','-fsSL','--retry','1','--max-time','45',u,'-o',str(tmp)],capture_output=True)
 if r.returncode:return False
 try:
    with Image.open(tmp) as im:
        assert im.size==(150,150) and im.mode=='RGBA'
        im.verify()
    tmp.rename(f);return True
 except Exception:return False
if __name__=='__main__':
 folder.mkdir(exist_ok=True)
 if not Path('cth.xml').exists():subprocess.run(['curl','-fsSL',root+'colormaps/v1.3/MODIS_VIIRS_Cloud_Top_Height.xml','-o','cth.xml'],check=True)
 with concurrent.futures.ThreadPoolExecutor(6) as pool:
    for i,ok in enumerate(pool.map(fetch,jobs)):
        if not ok or i%16==15:print(i,jobs[i],ok,flush=True)
