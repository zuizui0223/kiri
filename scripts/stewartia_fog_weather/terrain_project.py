import numpy as np,pickle,csv,math
from stations import mesh
from mountain_inputs import dem
from rasterio.errors import RasterioIOError
def center(k):
 return 100+int(k[2:4])+(int(k[5])*10+int(k[7])+.5)/80,(int(k[:2])*80+10*int(k[4])+int(k[6])+.5)/120
def gbif():
 with open('private_stewartia.csv',encoding='utf-8-sig') as f:
    for r in csv.DictReader(f):
        k=None
        if r['decimalLatitude'] and r['decimalLongitude'] and r['countryCode']=='JP':
            k=mesh(float(r['decimalLongitude']),float(r['decimalLatitude']))
        yield r,k
az=np.deg2rad(np.arange(360))[:,None]
r=np.arange(.1,6.01,.1)
dx=r*np.sin(az)/111.32
dy=r*np.cos(az)/111.32
def geom(x,y):
 a=x+dx/np.cos(np.deg2rad(y));b=y+dy
 ii=a.astype(int);jj=b.astype(int)
 z=np.empty(a.shape)
 for i in range(ii.min(),ii.max()+1):
    for j in range(jj.min(),jj.max()+1):
        mask=(ii==i)&(jj==j)
        if not mask.any():continue
        h=dem(i,j)
        z[mask]=h[np.minimum(((j+1-b[mask])*h.shape[0]).astype(int),h.shape[0]-1),((a[mask]-i)*h.shape[1]).astype(int)]
 z=np.roll(z,5,axis=0).reshape(36,10,-1).mean(1)
 base=z[:,r<=.5].mean()
 far=z[:,r>=3].mean(1)
 sky=np.arctan((z[:,r>=.5]-base)/(r[r>=.5]*1000)).max(1).clip(0)
 return base,far,sky
if __name__=='__main__':
 env=pickle.load(open('MCI.pkl','rb'))
 keys=set(env)|{k for _,k in gbif() if k}
 out={};missing=set()
 for i,k in enumerate(sorted(keys,key=lambda k:tuple(map(int,center(k)))+(k,))):
    try:out[k]=geom(*center(k))
    except RasterioIOError as err:missing.add(str(err))
    if i%3000==0:print(i,len(out),flush=True)
 print(len(keys),len(out),missing)
 pickle.dump(out,open('projection_dem.pkl','wb'))
