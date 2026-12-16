from pathlib import Path
import concurrent.futures,subprocess,numpy as np
def download(item):
 v,y=item
 l,h=(0,2) if v=='swe' else (5,7)
 p=Path(f'{v}{y}.dods')
 if not p.exists():
    url=f'https://thredds.northwestknowledge.net/thredds/dodsC/TERRACLIMATE_ALL/data/TerraClimate_{v}_{y}.nc.dods?{v}[{l}:1:{h}][1090:1:1559][9250:1:9799]'
    subprocess.run(['curl','-gfsSL','--retry','4','--max-time','120',url,'-o',str(p)+'.tmp'],check=True)
    Path(str(p)+'.tmp').rename(p)
with concurrent.futures.ThreadPoolExecutor(5) as pool:list(pool.map(download,[(v,y) for y in range(1991,2021) for v in ('swe','vpd')]))
import datetime
def read_tc(var,year):
    header,b=Path(f'{var}{year}.dods').read_bytes().split(b'Data:\n',1)
    assert f'{var}_{year}.nc'.encode() in header
    def get(n,typ):
        nonlocal b
        assert (np.frombuffer(b,'>i4',2)==n).all()
        a=np.frombuffer(b,typ,n,8)
        b=b[8+a.nbytes:]
        return a
    val=get(3*470*550,'>i4').reshape(3,470,550).astype(float)
    dates=[datetime.date(1900,1,1)+datetime.timedelta(days=float(day)) for day in get(3,'>f8')]
    assert all(t.year==year for t in dates)
    assert [t.month for t in dates]==([1,2,3] if var=='swe' else [6,7,8])
    yy=get(470,'>f8');xx=get(550,'>f8')
    assert not b and np.allclose(np.diff(yy),-1/30) and np.allclose(np.diff(xx),1/30)
    val[val<0]=np.nan
    assert (np.isfinite(val).sum((1,2))>10000).all()
    return val*(.1 if var=='swe' else .01),yy,xx
def normal(var):
    tot=0
    for y in range(1991,2021):
        v,y0,x0=read_tc(var,y)
        if y>1991:assert np.allclose(yy,y0) and np.allclose(xx,x0)
        yy,xx=y0,x0
        tot=tot+v
    return tot/30,yy,xx
winter,vy,vx=normal('swe')
summer,vy2,vx2=normal('vpd')
assert np.array_equal(vy,vy2) and np.array_equal(vx,vx2)
swe=winter.max(0)
vpd=summer.mean(0)
