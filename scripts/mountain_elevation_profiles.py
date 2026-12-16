"""Area-weighted terrain profiles of Kiri v2 model cloud fraction."""
import sys,csv,json,hashlib
from pathlib import Path
import numpy as np
from scipy.ndimage import label

def write(p,rows):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def build(root,out):
    out.mkdir(exist_ok=True,parents=True)
    profiles=[]; peaks=[]; contrasts=[]; metadata={}
    keys=['annual_model_cloud_fraction','day_model_cloud_fraction','night_model_cloud_fraction','night_minus_day_model_cloud_fraction']+[f'monthly_model_cloud_fraction_{i:02d}' for i in range(1,13)]
    for tile in ['N38E138','N30E130']:
        p=root/tile
        a,_,x,_,e,y=json.loads((p/'manifest.json').read_text())['grid']['transform']
        z=np.load(p/'summary.npz')
        m=z['mountain_class']>0
        lab,n=label(m,np.ones((3,3)))
        main=lab==np.bincount(lab.ravel())[1:].argmax()+1
        metadata[tile]=dict(full=int(m.sum()),main=int(main.sum()),max_m=float(z['dsm_height_m'][main].max()),hash=hashlib.sha256((p/'summary.npz').read_bytes()).hexdigest())
        r,c=np.where(m)
        h=z['dsm_height_m'][m].astype(float)
        data=np.array([z[k][m] for k in keys],float)
        assert np.isfinite(data).all() and np.allclose(data[2]-data[1],data[3],rtol=0,atol=1e-12)
        days=[31,28,31,30,31,30,31,31,30,31,30,31]
        assert np.max(abs(np.average(data[4:],axis=0,weights=days)-data[0]))<1e-6
        area=6371**2*np.radians(a)*(np.sin(np.radians(y+r*e))-np.sin(np.radians(y+(r+1)*e)))
        main=main[m]
        stencil=np.floor((x+(c+.5)*a)*4)*1000+np.floor((y+(r+.5)*e)*4)
        for domain,sel in [('main',main),('tile',np.ones_like(main))]:
            for step,shift in [(100,0),(50,0),(100,50),(200,0)]:
                bands=((h-shift)//step).astype(int)*step+shift
                records=[]
                for b in np.unique(bands[sel]):
                    q=sel&(bands==b)
                    records.append(dict(tile=tile,domain=domain,step_m=step,shift_m=shift,lo_m=b,hi_m=b+step,pixels=q.sum(),area_km2=area[q].sum(),mean_height_m=np.average(h[q],weights=area[q]),**dict(zip(keys,np.average(data[:,q],axis=1,weights=area[q])))))
                profiles.extend(records)
                assert abs(sum(v['area_km2'] for v in records)-area[sel].sum())<1e-8
                for minimum in [1,100,250]:
                    valid=[v for v in records if v['pixels']>=minimum]
                    for key in keys[:3]+keys[4:]:
                        best=max(valid,key=lambda v:v[key])
                        for ratio in [.8,.9,.95]:
                            belt=[best]
                            for direction in [-1,1]:
                                start=best['lo_m']
                                while True:
                                    start+=direction*step
                                    cand=next((v for v in valid if v['lo_m']==start and v[key]>=ratio*best[key]),None)
                                    if cand is None:break
                                    belt.append(cand)
                            low=min(v['lo_m'] for v in belt); high=max(v['hi_m'] for v in belt)
                            peaks.append(dict(tile=tile,domain=domain,step_m=step,shift_m=shift,min_pixels=minimum,metric=key,peak_lo=best['lo_m'],peak_hi=best['hi_m'],peak_value=best[key],peak_at_upper=best==valid[-1],ratio=ratio,belt_lo=low,belt_hi=high,lower_open=not any(v['hi_m']==low for v in valid),upper_open=not any(v['lo_m']==high for v in valid),belt_area_km2=sum(v['area_km2'] for v in belt)))
        if tile=='N30E130':
            lo=main&(h>=700)&(h<800); hi=main&(h>=1500)&(h<1600)
            for group in [stencil,np.floor((x+(c+.5)*a)*10)*1000+np.floor((y+(r+.5)*e)*10)]:
                weights=[]; diffs=[]; sizes=[]
                for g in np.unique(group[lo]):
                    l=lo&(group==g); u=hi&(group==g)
                    if min(l.sum(),u.sum())<10:continue
                    sizes.append([area[l].sum(),area[u].sum()])
                    weights.append(min(sizes[-1]))
                    diffs.append(np.average(data[:,u],axis=1,weights=area[u])-np.average(data[:,l],axis=1,weights=area[l]))
                if not weights:continue
                for i,k in enumerate(keys):
                    contrasts.append(dict(scale_deg=[.25,.1][int(group is not stencil)],metric=k,groups=len(weights),low_retained=sum(s[0] for s in sizes)/area[lo].sum(),high_retained=sum(s[1] for s in sizes)/area[hi].sum(),high_minus_low=np.average(diffs,axis=0,weights=weights)[i],positive_groups=int((np.array(diffs)[:,i]>0).sum())))
    for name,rows in [('profiles',profiles),('peaks',peaks),('contrasts',contrasts)]:write(out/(name+'.csv'),rows)
    (out/'metadata.json').write_text(json.dumps(metadata,indent=2))
if __name__=='__main__':build(Path(sys.argv[1]),Path(sys.argv[2]))
