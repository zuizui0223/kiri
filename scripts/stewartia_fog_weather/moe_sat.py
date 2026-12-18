from seq_weather import *
from PIL import Image
import xml.etree.ElementTree as ET,io
folder=Path('moe_sat');folder.mkdir(exist_ok=True)
jobs=[dt.date(y,5,26)+dt.timedelta(days=i) for y in years[::-1] for i in range(98)]
lookup=np.full(256**3,-1,np.int16)
for e in ET.parse('cth.xml').findall('.//ColorMapEntry'):
 if e.get('transparent')=='true':continue
 r,g,b=map(int,e.get('rgb').split(','))
 lookup[r*65536+g*256+b]=int(e.get('value')[1:].split(',')[0])+25
x,y=np.array([R[s][:2] for s in S]).T
i=np.floor((42-y)*25).astype(int);j=np.floor((x-127)*25).astype(int)
assert i.min()>6 and i.max()<318 and j.min()>6 and j.max()<418
def get(d):
 p=folder/f'{d}.npy'
 if p.exists():return
 url='https://gibs.earthdata.nasa.gov/wms/epsg4326/best/wms.cgi?SERVICE=WMS&REQUEST=GetMap&VERSION=1.1.1&LAYERS=MODIS_Terra_Cloud_Top_Height_Day&STYLES=&FORMAT=image/png&TRANSPARENT=TRUE&SRS=EPSG:4326&BBOX=127,29,144,42&WIDTH=425&HEIGHT=325&TIME='+str(d)
 raw=subprocess.check_output(['curl','-fsSL','--max-time','50','--retry','2',url])
 a=np.array(Image.open(io.BytesIO(raw)).convert('RGBA'),dtype=np.int32)
 assert a.shape==(325,425,4)
 h=lookup[(a[:,:,0]*256+a[:,:,1])*256+a[:,:,2]]
 h[a[:,:,3]!=255]=-1
 delta=np.arange(-6,7)
 H=h[i[:,None,None]+delta[None,:,None],j[:,None,None]+delta[None,None,:]]
 z=np.array([R[s][2] for s in S])[:,None,None]
 low=(H>0)&(H<=z+2000)
 def avg(m):return m.mean((1,2))
 np.save(p,np.stack([avg(low[:,5:8,5:8]),avg(low),avg(H>0),avg(H>z+4000)],1))
def run(d):
 try:get(d)
 except Exception as e:print(d,e,flush=True)
if __name__=='__main__':
 with concurrent.futures.ThreadPoolExecutor(7) as pool:list(pool.map(run,jobs))
