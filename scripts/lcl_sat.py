from pathlib import Path
import sys,io,time,numpy as np,pandas as pd,requests
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
out=Path('result');out.mkdir(exist_ok=True)
task=sys.argv[1]
# Fixed site inventory. Check coordinates against the observation metadata.
s=pd.read_csv(io.StringIO("""station,area,lat,lon,elev
maido,Reunion,-21.079,55.383,2200
FMEE,Reunion,-20.887,55.51,20
FMEP,Reunion,-21.32,55.425,18
cluj,Apuseni,46.7678,23.54006,459
LRCL,Apuseni,46.785,23.686,316
LROD,Apuseni,47.025,21.902,142
LRSB,Apuseni,45.786,24.091,456
LRTM,Apuseni,46.468,24.412,294
bucharest,CarpathianFront,44.344,26.012,77
LROP,CarpathianFront,44.572,26.102,95
LRBS,CarpathianFront,44.503,26.102,91
LRBV,CarpathianFront,45.706,25.523,538
limassol,Troodos,34.677,33.038,10
LCPH,Troodos,34.718,32.486,12
LCLK,Troodos,34.875,33.625,2
LCRA,Troodos,34.59,32.988,23
juelich,Eifel,50.908,6.413,111
EDDK,Eifel,50.866,7.143,92
ETNG,Eifel,50.961,6.042,90
EBLG,Eifel,50.637,5.443,201
EDFH,Eifel,49.949,7.263,503
kappelrodeck,BlackForest,48.59729,8.10794,199
EDSB,BlackForest,48.779,8.08,124
LFST,BlackForest,48.538,7.628,154
EDDS,BlackForest,48.69,9.222,389
LFSB,BlackForest,47.59,7.53,270
payerne,Jura,46.813,6.944,491
LSZB,Jura,46.914,7.497,510
LSGG,Jura,46.238,6.109,430
LSGC,Jura,47.084,6.793,1026
LSMP,Jura,46.843,6.915,446
"""))
times=[pd.Timestamp(y,m,d,10) for y in [2024,2025] for m in range(5,11) for d in [3,10,17,24]]
def get(url,**params):
    for j in range(3):
        try:
            r=requests.get(url,params=params,timeout=45);r.raise_for_status();return r
        except Exception:
            if j==2:raise
            time.sleep(2+j)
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
        except Exception as e:
            print('retry',item[0],item[1][0],str(e)[:100])
            time.sleep(1)
    return [[st,item[0],np.nan] for st in item[1][1].station]
if task=='satellite':
    with ThreadPoolExecutor(4) as ex:
        df=pd.DataFrame(sum(ex.map(sat,[(t,g) for t in times for g in s.groupby('area')]),[]),columns=['station','utc','bright'])
    print(df.bright.describe());df.to_csv(out/'sat.csv',index=False)
