"""Audit the 2020 reference, then compare weekly and daily reformation."""
import csv
from pathlib import Path
import numpy as np
import rasterio as rio
from scripts.lee_year import COUNTS,ROOT
from scripts.lee_terrain import targets,TILES
from scripts.mountain_runs import write

YEARS=(2020,2021)

def ratio(num,den):
    return np.divide(num,den,out=np.zeros_like(num,dtype=float),where=den>0)

def compare(x,counts,minimum=5,fixed=None):
    # x is a 2 mountains x 8 metrics x terrain classes array of weighted counts.
    n=x[:,4];r=x[:,5]
    assert np.all(r<=n) and np.all(x[:,7]<=x[:,6]) and np.all(x[:,6]<=r)
    supported=(counts>=minimum).all(axis=0)&(n>0).all(axis=0)
    mass=(n/n.sum(1,keepdims=True)).min(0)*supported
    if fixed is not None:mass=fixed*supported
    if not mass.sum():return None,mass
    w=mass/mass.sum()
    pct=ratio(r,n)*100
    d=dict(strata=int(supported.sum()),shared_mass_pct=mass.sum()*100,
           sado_higher=int(np.sum(supported&(pct[1]>pct[0]))))
    for label,arr in [('ref',pct),('ref250',100*ratio(x[:,6],n)),('ref500',100*ratio(x[:,7],n)),
                      ('repeat',100*ratio(x[:,3],x[:,2]))]:
        y,s=arr@w
        d.update({label+'_yaku_pct':y,label+'_sado_pct':s,label+'_delta_pp':s-y})
    return d,mass

def input_day(tile,year,day):
    with np.load(ROOT/'days'/f'{year}070{day}_{tile}.npz') as a:
        assert a['tile']==tile and list(a['fields'])==COUNTS
        np.testing.assert_array_equal(a['utc'],np.datetime64(f'{year}-07-0{day}T00','h')+np.arange(24))
        v=a['stats'];s=a['sectors']
    assert np.all(v<=24) and v.shape[0]==len(COUNTS) and s.shape==(16,len(COUNTS))
    return v,s

def check_reference(tile,site,v):
    rows=[]
    for i,k in [(1,'eligible'),(2,'net'),(3,'net_repeat'),(4,'net_end001'),(5,'reformed')]:
        with rio.open(f'lee/layers/{tile}/20200701-07/{k}.tif') as f:
            rr,cc=rio.transform.rowcol(f.transform,site['lon'],site['lat'])
            ref=f.read(1)[rr,cc]
            diff=np.abs(v[i].astype(float)-ref)
            rows.append(dict(tile=tile,field=k,pixels=len(rr),discordant=int((diff>0).sum()),max_abs=float(diff.max())))
            np.testing.assert_array_equal(ref,v[i])
    return rows

def main():
    sites=[targets(tile) for tile in TILES]
    kset=np.union1d(*[np.unique(s['key']) for s in sites])
    idx=[np.searchsorted(kset,s['key']) for s in sites]
    counts=np.stack([np.bincount(k,minlength=len(kset)) for k in idx])
    agg={};qc=[];wind=[];info=[];out=[]
    for year in YEARS:
        regions=[]
        for tile,site,k in zip(TILES,sites,idx):
            data=[input_day(tile,year,day) for day in range(1,8)]
            v=np.stack([p[0] for p in data]);ss=np.stack([p[1] for p in data])
            assert v.shape[2]==len(site['w'])
            np.testing.assert_allclose(ss.sum(1),v@site['w'],atol=1.e-6,rtol=1.e-10)
            if year==2020:qc.extend(check_reference(tile,site,v.sum(0)))
            def groups(d):
                return np.stack([np.bincount(k,weights=z*site['w'],minlength=len(kset)) for z in d])
            vl=np.stack([groups(a) for a in v])
            regions.append(vl)
            for day in range(8):
                sectors=ss[day-1] if day else ss.sum(0)
                metric=vl[day-1] if day else vl.sum(0)
                sums=metric.sum(1)
                count=(v[day-1] if day else v.sum(0)).sum(1)
                info.append(dict(year=year,day=day,tile=tile,**dict(zip(COUNTS,count)),raw_ref_pct=100*sums[5]/sums[4],
                     ref_per_eligible_pct=100*sums[5]/sums[1],end_per_eligible_pct=100*sums[4]/sums[1],
                     modal_end_bearing=int(sectors[:,4].argmax())*22.5,
                     modal_end_share_pct=sectors[:,4].max()*100/sums[4]))
                for i,row in enumerate(sectors):
                    wind.append(dict(year=year,day=day,tile=tile,upwind_deg=i*22.5,
                                     end_share_pct=100*row[4]/sums[4],ref_pct=100*row[5]/row[4] if row[4]>0 else '',
                                     weighted_end=row[4],weighted_ref=row[5]))
        agg[year]=np.stack(regions)
    weights=[]
    for year,x in agg.items():
        total=x.sum(1)
        for minimum in [5,1,20]:
            d,w=compare(total,counts,minimum)
            out.append(dict(year=year,period='week',day=0,min_pixels=minimum,**d))
            if minimum==5:weights.append(w)
        for day in range(1,8):
            for label,a in [('day',x[:,day-1]),('omit',np.delete(x,day-1,axis=1).sum(1))]:
                d,_=compare(a,counts)
                if d is None:raise ValueError((year,label,day,'no shared support'))
                out.append(dict(year=year,period=label,day=day,min_pixels=5,**d))
    fixed=np.minimum(*weights)
    for year,x in agg.items():
        d,_=compare(x.sum(1),counts,fixed=fixed)
        out.append(dict(year=year,period='fixed',day=0,min_pixels=5,**d))
    for name,tab in [('year_contrast',out),('year_wind',wind),('year_totals',info),('year_qa',qc)]:
        write(ROOT/(name+'.csv'),tab)
    for row in out:
        if row['period']=='week' and row['min_pixels']==5:print(row)
if __name__=='__main__':main()
