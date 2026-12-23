"""Paired within-km replication. All frequencies in percentage points."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd

def weights(m):
    x=np.arange(50)*20
    y=np.arange(0,1000,m)[:,None]
    return np.maximum(0,np.minimum(y+m,x+20)-np.maximum(y,x))/m

def maps(a):
    out={}
    for m in (20,100,250,500):
        w=weights(m)
        b=a if m==20 else w@a@w.T
        out[str(m)]=b-b.mean((-1,-2),keepdims=True)
        parent={20:5,250:2,500:2}.get(m)
        if m==100: parent=5
        if m!=500:
            c=b.reshape(len(b),-1,parent,b.shape[2]//parent,parent)
            out[f'{m}_within_{m*parent}']=c-c.mean((2,4),keepdims=True)
    return out

def compare(a,b):
    rows=[]
    mb=maps(b)
    for k,x in maps(a).items():
        y=mb[k].reshape(len(x),-1)
        x=x.reshape(len(x),-1)
        u,v,c=(z.mean(1) for z in (x*x,y*y,x*y))
        r=np.divide(c,np.sqrt(u*v),out=np.full_like(c,np.nan),where=u*v>1e-20)
        rows.append(pd.DataFrame(dict(scale=k,u=u,v=v,c=c,r=r)))
    return pd.concat(rows)

def tile(t):
    from s2_cloud import read_scl
    from pyproj import Transformer
    d=pd.read_csv('inv/scenes.csv')
    d=d[d.tile==t].copy()
    d['dt']=pd.to_datetime(d.datetime,utc=True,format='ISO8601')
    _,p=read_scl(d.scl.iloc[0])
    tr=p['transform']
    assert tr.a==20 and tr.e==-20
    # interior 100 km MGRS square, aligned despite S2 edge offsets
    left=round(tr.c/100000)*100000
    top=round(tr.f/100000)*100000
    x,y=np.meshgrid(left+np.arange(1000,100000,4000),top-np.arange(1000,100000,4000))
    lon,lat=Transformer.from_crs(p['crs'],4326,always_xy=True).transform(x+500,y-500)
    ok=(np.floor((lon+180)/6)+1==int(t[:2]))
    x,y=x[ok],y[ok]
    i=((tr.f-y)/20).round().astype(int)[:,None,None]+np.arange(50)[None,:,None]
    j=((x-tr.c)/20).round().astype(int)[:,None,None]+np.arange(50)[None,None,:]
    assert i.min(initial=0)>=0 and j.min(initial=0)>=0 and i.max(initial=0)<p['height'] and j.max(initial=0)<p['width']
    n=np.zeros((2,12,len(x)),int)
    counts=np.zeros((*n.shape,50,50),np.uint16)
    land=np.zeros((len(x),2),np.int64)
    def read(row):
        try: a,q=read_scl(row.scl)
        except Exception as e:
            print(row.id,str(e)[:150],flush=True)
            return None
        assert q['transform']==tr and q['crs']==p['crs']
        return a[i,j]
    failures=[]
    with ThreadPoolExecutor(8) as pool:
        for z,(row,a) in enumerate(zip(d.itertuples(),pool.map(read,d.itertuples()))):
            if a is None:
                failures.append(row.id)
                continue
            h=int(row.dt.year>=2022)
            m=row.dt.month-1
            good=((a>=2)&(a<=11)).all((1,2))
            n[h,m]+=good
            counts[h,m]+=((a==8)|(a==9))&good[:,None,None]
            land[:,0]+=((a==4)|(a==5)).sum((1,2))*good
            land[:,1]+=(a==6).sum((1,2))*good
            if z%100==0: print(t,z,len(d),flush=True)
    assert len(failures)<=.05*len(d)
    keep=(n.min((0,1))>=3)&(n.sum(1).min(0)>=100)&(land[:,0]>9*land[:,1])
    Path('out').mkdir(exist_ok=True)
    Path(f'out/{t}.json').write_text(json.dumps(dict(tile=t,scenes=len(d),failed=failures,candidates=len(x),eligible=int(keep.sum()),years=d.dt.dt.year.value_counts().to_dict())))
    rows=[]
    for idx in np.array_split(np.where(keep)[0],max(1,int(keep.sum())//50)):
        if not len(idx): continue
        b=counts[:,:,idx]
        v=n[:,:,idx,None,None]
        for mode,f in [('monthly',(b/v).mean(1)),('pooled',b.sum(1)/v.sum(1))]:
            s=compare(*(100*f))
            s['mode']=mode
            s['tile']=t
            s['x']=x[idx][s.index]
            s['y']=y[idx][s.index]
            s['early']=v[0].sum(0).ravel()[s.index]
            s['late']=v[1].sum(0).ravel()[s.index]
            rows.append(s)
    if rows: pd.concat(rows).to_csv(f'out/{t}.csv.gz',index=False)
    print(t,len(x),keep.sum())

def summary():
    files=list(Path('out').glob('*.json'))
    audits=[json.loads(p.read_text()) for p in files]
    df=pd.concat(pd.read_csv(p) for p in Path('out').glob('*.csv.gz'))
    rng=np.random.default_rng(20261223)
    rows=[]
    for (mode,k),d in df.groupby(['mode','scale']):
        s=d.groupby('tile')[['u','v','c']].sum().to_numpy()
        u,v,c=s.sum(0)
        a,b,e=(rng.multinomial(len(s),np.ones(len(s))/len(s),size=5000)@s).T
        r=e/np.sqrt(a*b)
        gain=(2*e-a)/b
        rows.append(dict(mode=mode,scale=k,tiles=len(s),cells=len(d),defined=d.r.count(),median_r=d.r.median(),
            positive=(d.r.dropna()>0).mean(),r=c/np.sqrt(u*v),lo=np.quantile(r,.025),hi=np.quantile(r,.975),
            gain=(2*c-u)/v,gain_lo=np.quantile(gain,.025),gain_hi=np.quantile(gain,.975),
            early_sd_pp=np.sqrt(u/len(d)),late_sd_pp=np.sqrt(v/len(d)),cov_pp2=c/len(d)))
    report=pd.DataFrame(rows)
    print(report.to_string(index=False))
    report.to_csv('out/summary.csv',index=False)
    Path('out/README.md').write_text(f'{len(files)}/149 tiles processed. {sum(len(a["failed"]) for a in audits)} scene reads failed. See protocol at analysis/s2-split-20261223.\n\n'+report.round(5).to_markdown(index=False))
    assert len(files)==149 and sum(a['scenes'] for a in audits)==120096

def test():
    for m in (20,100,250,500):
        w=weights(m)
        assert np.allclose(w.sum(1),1) and np.allclose(w.sum(0),20/m)
    a=np.random.default_rng(9).normal(size=(4,50,50))
    assert np.allclose(compare(a,a+3).r,1)
    assert np.allclose(compare(a,1-a).r,-1)
    assert compare(a,a*0).r.isna().all()
    assert np.allclose(maps(a)['20_within_100'].mean((2,4)),0)
    print('OK')
if __name__=='__main__':
    if sys.argv[1]=='summary': summary()
    elif sys.argv[1]=='test': test()
    else: tile(sys.argv[1])
