"""Area-weighted common-support terrain comparisons. Descriptive only."""
from pathlib import Path
import numpy as np
import rasterio as rio
from scripts.mountain_runs import write
from scripts.lee_check import ROOT
TILES=['N30E130','N38E138']
def gather(tile,m):
    with rio.open(f'layers/{tile}/static/{tile}_static_dsm_height_m.tif') as f:
        h=f.read(1); tr=f.transform
    def read(p):
        with rio.open(p) as f:
            assert f.shape==h.shape and f.transform.almost_equals(tr)
            return f.read(1)
    n,r,a,b=[read(ROOT/'layers'/tile/f'2020{m:02d}01-07'/(k+'.tif')) for k in ['net','net_repeat','net_end001','reformed']]
    with rio.open(f'flux/{tile}_{m:02d}.tif') as f:
        c0,r0=~f.transform*(tr.c,tr.f)
        win=rio.windows.Window(round(c0),round(r0),h.shape[1],h.shape[0])
        assert f.window_transform(win).almost_equals(tr)
        s,up=f.read([f.descriptions.index(k)+1 for k in ['slope_deg','upslope_azimuth']],window=win)
    y,x=np.where((h>=300)&(h<1000)&(n>=0)&(s>=0)&(up>=0))
    w=np.cos(np.deg2rad(tr.f+(y+.5)*tr.e))
    el=np.floor(h[y,x]/100).astype(int)
    grade=np.floor(s[y,x]/5).astype(int)
    angle=np.floor(((up[y,x]+180+22.5)%360)/45).astype(int)
    vals=np.array([q[y,x] for q in [n,r,a,b]])
    return el,grade,angle,w,vals

def groups(t,by):
    el,grade,angle,w,x=t
    cells={'raw':np.zeros_like(el),'height':el,'height_slope':el*100+grade,
        'height_aspect':el*10+angle,'all':el*1000+grade*10+angle}[by]
    def split(k):return np.bincount(cells,weights=k)
    bins=np.stack([split(np.ones(len(w))),split(w),*[split(w*v) for v in x]],axis=1)
    return {k:a for k,a in enumerate(bins) if a[0]>0}

def main():
    strata=[];summary=[]
    for m in [2,7]:
        sites=[gather(tile,m) for tile in TILES]
        for by in ['raw','height','height_slope','height_aspect','all']:
            tables=[groups(v,by) for v in sites]
            for minimum in ([1,5,20] if by=='all' else [5]):
                keys=sorted(set(tables[0])&set(tables[1]))
                keys=[k for k in keys if all(z[k][0]>=minimum and z[k][4]>0 for z in tables)]
                a=np.array([[z[k] for k in keys] for z in tables])
                pixels,area,n,r,arr,ref=a.transpose(2,0,1)
                # Standardize on each site's distribution of eligible end-liquid events.
                # Raw has one class. For other models, normalize the overlap in the event composition.
                comp=arr/np.array([sum(v[4] for v in z.values()) for z in tables])[:,None]
                weight=comp.min(0);weight=weight/weight.sum()
                pct=ref/arr*100
                freq=r/n*100
                form=np.divide(ref*100,r,out=np.full_like(ref,np.nan),where=r>0)
                end=arr/n*100
                for i,tile in enumerate(TILES):
                    vals=dict(month=m,terrain=by,min_pixels=minimum,tile=tile)
                    summary.append(dict(**vals,strata=len(keys),pixels=int(pixels[i].sum()),
                          coverage_pct=100*comp[i].sum(),overlap_pct=100*comp.min(0).sum(),reformation_pct=weight@pct[i],
                          repeat_pct=weight@freq[i],formed_per_repeat_pct=(weight@form[i] if np.isfinite(form[i]).all() else ""),end_pct=weight@end[i],
                          n_sado_higher=int((pct[1]>pct[0]).sum()),weight_sado_higher_pct=100*weight@(pct[1]>pct[0])))
                    for j,k in enumerate(keys):
                        strata.append(dict(**vals,cell=k,pixels=int(pixels[i,j]),weight=weight[j],reformation_pct=pct[i,j],
                              repeat_pct=freq[i,j],formed_per_repeat_pct=(form[i,j] if r[i,j]>0 else ""),end_pct=end[i,j]))
    write('lee/terrain_summary.csv',summary)
    write('lee/terrain_strata.csv',strata)
if __name__=='__main__':main()
