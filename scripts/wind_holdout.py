"""Upwind terrain on repeated low-cloud / clear pairs."""
from pathlib import Path
import numpy as np,pandas as pd,json
from rasterio.io import MemoryFile
from scripts.global_visibility import session,get

s=session()

def terrain(d):
    axis=np.arange(-8,9)*120
    x,y=np.meshgrid(axis,-axis)
    lat=d.lat.to_numpy()[:,None]+y.ravel()/111200
    lon=d.lon.to_numpy()[:,None]+x.ravel()/(111200*np.cos(np.radians(d.lat.to_numpy()[:,None])))
    return sample(lat,lon).reshape(-1,17,17)

cache={}
def sample(lat,lon):
    z=np.full(lat.shape,np.nan,np.float32)
    tiles=np.floor(lat).astype(int)*1000+np.floor(lon).astype(int)
    for code in np.unique(tiles):
        south=int(np.ceil(code/1000))
        west=int(code-1000*south)
        name=f"Copernicus_DSM_COG_30_N{south:02d}_00_W{-west:03d}_00_DEM"
        sel=tiles==code
        if sel.sum()<1:continue
        if code not in cache:
            raw=get(s,f"https://copernicus-dem-90m.s3.amazonaws.com/{name}/{name}.tif").content
            with MemoryFile(raw) as f,f.open() as src:
                cache[code]=(src.read(1,masked=True).filled(np.nan),~src.transform)
        a,inv=cache[code]
        col,row=inv*(lon[sel],lat[sel])
        z[sel]=a[row.astype(int).clip(0,a.shape[0]-1),col.astype(int).clip(0,a.shape[1]-1)]
    assert np.isfinite(z).all() and z.min()>-100 and z.max()<4000
    return z


files=sorted(Path("data").glob("*.csv.gz"))
assert len(files)==36
d=pd.concat([pd.read_csv(p) for p in files],ignore_index=True)
d=d[(d.dq==0)&d.mask_value.isin([0,1])].copy()

assert not d.duplicated(["slot","row","col"]).any()
d["pid"]=d.row*10000+d.col
loc=d.drop_duplicates("pid")
z=terrain(loc)
d["elev"]=d.pid.map(pd.Series(z.mean(axis=(1,2)),index=loc.pid))
d["east"]=d.pid.map(pd.Series((z[:,:,16]-z[:,:,0]).mean(axis=1)/1920,index=loc.pid))
d["north"]=d.pid.map(pd.Series((z[:,0,:]-z[:,16,:]).mean(axis=1)/1920,index=loc.pid))
d["u"]=d["10m_u_component_of_wind"]
d["v"]=d["10m_v_component_of_wind"]
d["speed"]=np.hypot(d.u,d.v)
d["rise"]=d.u*d.east+d.v*d.north
d["angle"]=np.degrees(np.arctan2(d.v,d.u))
d["cell"]=d.ilat*10000+d.ilon
low=(d.mask_value==1)&(d.Phaseq==0)&d.Phase.isin([1,2])&(d.HTq==0)&d.HT.between(0,3000)
d["visible"]=low|d.mask_value.eq(0)
d["lowcontext"]=(d.HTq==0)&d.HT.between(0,3000)
Path("out").mkdir(exist_ok=True)

d=d[d.visible & (d.speed>=2)].reset_index(drop=True)
d["lcl"]=125*(d["2m_temperature"]-d["2m_dewpoint_temperature"]).clip(lower=0)
assert np.isfinite(d.lcl).all()
rows=[]
for (cell,day),q in d.groupby(["cell","slot"]):
    if q.mask_value.nunique()!=2:continue
    assert q.angle.nunique()==1 and q.lcl.nunique()==1
    x,y=q[q.mask_value==1],q[q.mask_value==0]
    i,j=np.where(abs(x.elev.to_numpy()[:,None]-y.elev.to_numpy())<=50)
    if not len(i):continue
    a,b=x.pid.to_numpy()[i],y.pid.to_numpy()[j]
    rows.append(pd.DataFrame(dict(pair=np.minimum(a,b)*100000000+np.maximum(a,b),
        cell=cell,slot=day,side=a<b,angle=q.angle.iloc[0],box=q.box.iloc[0],
        pos=x.index.to_numpy()[i],neg=y.index.to_numpy()[j])))
f=pd.concat(rows,ignore_index=True)
assert not f.duplicated(["pair","slot"]).any()
f=f[f.pair.duplicated(keep=False)].reset_index(drop=True)
t=f.reset_index().merge(f.reset_index(),on="pair",suffixes=("","2"))
t=t[t.slot<t.slot2].copy()
t["turn"]=abs((t.angle-t.angle2+180)%360-180)
t["flip"]=t.side!=t.side2
stable=t[t.turn<=45].copy()
reverse=t[t.turn>=135].copy()
def flip_rate(v):
    return v.groupby(["slot","slot2","cell"]).flip.mean().groupby(level=[0,1]).mean()
a0,a1=flip_rate(stable),flip_rate(reverse)
dates=np.unique(np.concatenate([a.index.to_frame(index=False).values.ravel() for a in [a0,a1]]))
def omit(a,i):
    return a[(a.index.get_level_values(0)!=i)&(a.index.get_level_values(1)!=i)].mean()
jk=np.array([omit(a1,i)-omit(a0,i) for i in dates])
delta=a1.mean()-a0.mean()
e=1.96*jk.std()*np.sqrt(len(jk)-1)
control=dict(stable=[len(stable),a0.mean()],reverse=[len(reverse),a1.mean()],difference=[delta,delta-e,delta+e])
print("RESULT","switch",json.dumps(control,separators=(",",":"),allow_nan=False))
t=t[t.turn>=135].reset_index(drop=True)
assert set(d.slot)=={20240000+m*100+j for m in range(1,13) for j in [3,21,27]}
assert len(t)>0
q=d.loc[np.unique(t[["pos","neg","pos2","neg2"]].values)]
lat,lon=q.lat.values,q.lon.values
u,v=(q.u/q.speed).values,(q.v/q.speed).values
dx=1/(111200*np.cos(np.radians(lat)))
def path(x,y):
    base=q.elev.values.copy()
    prev=base.copy()
    drop=np.zeros_like(base)
    penalty=drop.copy()
    peak=base.copy()
    for km in [1,2,3,5,7,10]:
        h=np.mean([sample(lat+(km*1000*y+j)/111200,lon+(km*1000*x+i)*dx)
                   for i,j in [(0,0),(450,0),(-450,0),(0,450),(0,-450)]],axis=0)
        # Traverse outwards. A higher outer point means descent towards target.
        drop+=np.maximum(h-prev,0)
        penalty=np.where(h<base,drop,penalty)
        base=np.minimum(base,h)
        peak=np.maximum(peak,h)
        prev=h
        if km in [5,10]:yield km,q.elev.values-base,penalty,peak-q.elev.values
scores={}
for direction,x,y in [('up',-u,-v),('down',u,v),('left',-v,u),('right',v,-u)]:
    for km,h,loss,barrier in path(x,y):
        for kind,z in [('rise',h),('penalty',h-loss),('ridge',h-barrier)]:
            scores[f'{kind}_{km}_{direction}']=pd.Series(z,index=q.index)
print("SAMPLES",len(q),q.lcl.describe(),flush=True)
def contrast(z,k):
    return z.loc[t["pos"+k]].values-z.loc[t["neg"+k]].values
def hit(a):
    return .5+.5*np.sign(a)
def summarize(g):
    a=g.groupby(["slot","slot2","cell"])[["acc","down","cross","active","gain","order"]].mean().groupby(level=[0,1]).mean()
    days=np.union1d(*a.index.to_frame(index=False).values.T)
    jk=np.array([a[(a.index.get_level_values(0)!=i)&(a.index.get_level_values(1)!=i)].mean().values for i in days])
    m=a.mean().values
    e=1.96*np.std(jk,axis=0)*np.sqrt(len(days)-1)
    return dict(n=len(g),pairs=g.pair.nunique(),cells=g.cell.nunique(),dates=len(days),datepairs=len(a),
        **{k:list(v) for k,v in zip(a.columns,np.stack([m,m-e,m+e],axis=1).round(6))})
out={"switch":control}
for kind in ["rise","penalty","ridge"]:
    for km in [10,5]:
        key=f"{kind}_{km}"
        for direction in ["up","down","left","right"]:
            z=scores[key+"_"+direction]
            a,b=contrast(z,""),contrast(z,"2")
            t[direction]=(hit(a)+hit(b))/2
            t[direction+"_order"]=hit(a+b)
            if direction=="up":
                t["active"]=((a!=0)*1.+(b!=0)*1.)/2
                t["order"]=hit(a+b)
                t["predswitch"]=(a*b>0)==t.flip
                t["decisive"]=(a!=0)&(b!=0)
        t["acc"]=t.up
        t["cross"]=(t.left+t.right)/2
        t["gain"]=t.up-t.down
        r={"all":summarize(t),"switched":summarize(t[t.flip])}
        for label,group in t[t.decisive].groupby('predswitch'):
            r['predict_switch' if label else 'predict_stay']=[len(group),float(group.flip.mean())]
        if km in (5,10):
            c=t[t.flip].copy()
            c["acc"]=c.up_order
            c["down"]=c.down_order
            c["cross"]=(c.left_order+c.right_order)/2
            c["gain"]=c.acc-c.down
            c["order"]=c.acc-c.cross
            r["ordering"]=summarize(c)
            if kind=="rise":
                t.loc[c.index,f"ref_{km}"]=c.acc
            else:
                c["gain"]=c.acc-c[f"ref_{km}"]
                r["delta_vs_rise"]=summarize(c)["gain"]
            def mean_order(v):
                return v.groupby(["slot","slot2","cell"]).acc.mean().groupby(level=[0,1]).mean().mean()
            r["omit_day"]={str(i):mean_order(c[(c.slot!=i)&(c.slot2!=i)]) for i in np.union1d(c.slot,c.slot2)}
            r["omit_box"]={str(i):mean_order(c[c.box!=i]) for i in c.box.unique()}
            r["pair_equal"]=float(c.groupby("pair").acc.mean().mean())
            r["cell_equal"]=float(c.groupby("cell").acc.mean().mean())
            r["raw"]=float(c.acc.mean())
            r["year"]={str(i):[len(v),mean_order(v)] for i,v in c[c.slot//10000==c.slot2//10000].groupby(c.slot//10000)}
        if km==10:
            for name,g in [('south',t[t.box<2]),('north',t[t.box>=2]),('strict',t[t.turn>=150])]:
                r[name]=summarize(g[g.flip])
            t.to_csv("out/"+key+".csv.gz",index=False)
        out[key]=r
        print("RESULT",key,json.dumps(r,separators=(",",":"),allow_nan=False),flush=True)
Path("out/results.json").write_text(json.dumps(out,indent=2))
