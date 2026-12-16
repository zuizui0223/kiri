"""Paired comparisons, model sensitivity and illustrative profiles for Kiri."""
import csv
from pathlib import Path
import numpy as np
from scripts.lee_paths import terrain_sections
from scripts.lee_model import cases
from scripts.mountain_runs import write
from scripts.parcel_lcl import numerical,bolton_logsat

ROOT=Path('lee')
def load(m,agl=100):
    return dict(np.load(ROOT/f"paths_{m:02d}{'_200' if agl==200 else ''}.npz"))
def shared(a):
    return (a['clear'][:,::2]&a['clear'][:,1::2]).repeat(2,axis=1)
def resolution(a,step):
    with open('horizon/pair_check.csv') as f:rows=[r for r in csv.DictReader(f) if r['retained']=='1']
    row,col,h=[np.array([float(r[k]) for r in rows],dtype=dt) for k,dt in [('row',int),('col',int),('dsm',float)]]
    b=dict(a)
    b['terrain'],_,_=terrain_sections(a['u'],a['v'],a['lat'],a['lon'],row,col,h,np.arange(0,5001,step))
    np.testing.assert_allclose(b['terrain'][...,::100//step],a['terrain'],rtol=0,atol=1.e-8)
    return b
def panel(a,mask,**opts):
    t,j=np.where(mask)
    b=cases(a,mask,**opts)
    speed=a['speed'][mask]*opts.get('wind',1.)
    b.update(t=t,j=j,pair=a['pair'][j],speed=speed,archive_ridge=a['ridge'][mask],archive_net=a['net'][mask],
             after_s=b['after_m']/speed,extra_s=b['extra_m']/speed,
             target_cf=a['target_cf'][mask],target_lwc=a['target_lwc'][mask]*1.e6)
    return b
def summary(b,subset,month,scenario):
    r=b['ridge_exact']&subset;n=b['net_exact']&subset
    def med(key):return np.median(b[key][r])
    row=dict(month=month,scenario=scenario,site_hours=subset.sum(),ridge=r.sum(),distinct_pair_count=len(np.unique(b['pair'][r])),
             distinct_hours=len(np.unique(b['t'][r])),net=n.sum(),net_multiple=(n&(b['episodes']>=2)).sum(),
             net_reformed=(n&(b['formation_count']>=2)&(b['end_gkg']>0)).sum(),net_arrived=(n&(b['end_gkg']>=.01)).sum(),
             ridge_warm=(r&(b['min_K']>=273.15)).sum(),ridge_formed=(r&(b['max_gkg']>0)).sum(),
             ridge_peak001=(r&(b['max_gkg']>=.01)).sum(),ridge_multiple=(r&(b['episodes']>=2)).sum(),
             ridge_end_any=(r&(b['end_gkg']>0)).sum(),ridge_end0001=(r&(b['end_gkg']>=.001)).sum(),
             ridge_end001=(r&(b['end_gkg']>=.01)).sum(),ridge_end005=(r&(b['end_gkg']>=.05)).sum(),
             ridge_end001_pct=100*(b['end_gkg'][r]>=.01).mean())
    for gap in (0,100,250,500):
        row['net_return_'+str(gap)]=int((n&(b['end_gkg']>=.01)&(b['maxgap_m']>0)&(b['maxgap_m']>=gap-1.e-7)).sum())
    for k in ['after_m','after_s','extra_m','extra_s','deficit_m','max_gkg','cross_gkg','speed','critical_um']:
        row['median_'+k]=med(k)
    row.update(q25_extra_m=np.quantile(b['extra_m'][r],.25),q75_extra_m=np.quantile(b['extra_m'][r],.75),
               q95_extra_m=np.quantile(b['extra_m'][r],.95),max_end_gkg=b['end_gkg'][r].max(),
               median_subsat_pct=100*np.median(b['deficit_s'][r]/b['after_s'][r]),
               n_era_target_cf50=(r&(b['target_cf']>=.50)).sum())
    return row

def example(a,b,m):
    # All cases chosen by explicit rule. Main profile keeps the previously published pair-hour.
    mask=b['ridge_exact']
    t,j=b['t'],b['j']
    examples=[]
    if m==7:examples=[('pair5_A',35,4),('pair5_B',35,5)]
    for label,flt in [('largest_residual',mask),('first_reform',b['net_exact']&(b['maxgap_m']>=100.-1.e-7)&(b['end_gkg']>=.01))]:
        ix=np.flatnonzero(flt)
        k=ix[np.argmax(b['end_gkg'][ix])] if label=='largest_residual' else ix[0]
        examples.append((label,t[k],j[k]))
    profiles=[];info=[]
    for label,hour,site in examples:
        idx=(np.array([hour]),np.array([site]))
        run=cases(a,idx,trace=True)
        height=a['terrain'][hour,site]+100
        # Subdivide the model's piecewise-linear terrain without changing topography.
        dense=dict(a);dense['terrain']=np.interp(np.arange(0,5001,5),np.arange(0,5001,100),height-100)[None,None,:]
        for key in ['speed','T','p','q','D']:dense[key]=a[key][idx].reshape((1,1))
        dense_out=cases(dense,([0],[0]),trace=True,dt=.05)
        meta=dict(month=m,example=label,pair=a['pair'][site],side='AB'[site%2],utc=str(a['utc'][hour])[:13],speed=a['speed'][idx][0])
        info.append(dict(**meta,**{k:v[0] for k,v in run.items() if k!='series'}))
        for i,(hz,mass) in enumerate(zip(dense['terrain'][0,0]+100,dense_out['series'][0])):
            profiles.append(dict(**meta,x_m=i*5,h_m=hz,LCL_m=height[0]+run['D_exact'][0],gkg=mass))
    return info,profiles

def main():
    rows=[];geo=[];summary_by_pair=[];sample=[];profile=[];examples=[];bins=[];sta=[]
    for m in (2,7):
        a=load(m);a2=load(m,200)
        mask=shared(a);b=panel(a,mask)
        r=b['ridge_exact'];n=b['net_exact']
        np.testing.assert_allclose(b['D_exact'],numerical(a['p'][mask],a['T'][mask],a['q'][mask],bolton_logsat),rtol=0,atol=.0001)
        t,j=b['t'],b['j']
        old=b['archive_ridge'];on=b['archive_net']
        geo.append(dict(month=m,n=len(r),old_ridge=old.sum(),new_ridge=r.sum(),old_net=on.sum(),new_net=n.sum(),
                        both_ridge=(old&r).sum(),old_ridge_to_net=(old&n).sum(),old_short_to_net=(~old&~on&n).sum(),
                        old_short_to_ridge=(~old&~on&r).sum(),changed=((old!=r)|(on!=n)).sum()))
        np.savez_compressed(ROOT/f'panel_{m:02d}.npz',**b)
        for label,sub in [('base',np.ones_like(r)),('A',j%2==0),('B',j%2==1),
                          ('warm',b['min_K']>=273.15),('archive_ridge',old),
                          ('both_100_200',shared(a2)[mask]),('peak10m',b['peak_excess_m']>=10)]:
            rows.append(summary(b,sub,m,label))
        for label,opts in [('N30',dict(N=3e7)),('N300',dict(N=3e8)),('wind_half',dict(wind=.5)),('wind_1.5',dict(wind=1.5)),
                           ('G70',dict(G=70)),('G130',dict(G=130)),('slow_evap',dict(wind=1.5,N=3e7,G=70)),
                           ('fast_evap',dict(wind=.5,N=3e8,G=130)),('step005',dict(dt=.05)),
                           ('step50',{}),('step25',{}),('agl200',{})]:
            alt=a2 if label=='agl200' else (resolution(a,int(label[4:])) if label in ('step50','step25') else a)
            c=panel(alt,shared(alt),**opts);sel=np.ones_like(c['ridge_exact'])
            rows.append(summary(c,sel,m,label))
            if label=='agl200':
                rows.append(summary(c,mask[shared(alt)],m,'agl200_both'))
            else:
                common=r&c['ridge_exact']
                sta.append(dict(month=m,scenario=label,joint_ridge=common.sum(),lost=(r&~c['ridge_exact']).sum(),
                    added=(c['ridge_exact']&~r).sum(),end001_both_base=(common&(b['end_gkg']>=.01)).sum(),
                    end001_both_scenario=(common&(c['end_gkg']>=.01)).sum(),
                    end001_switch=(common&((b['end_gkg']>=.01)!=(c['end_gkg']>=.01))).sum(),
                    mae_extra_m=np.mean(abs(c['extra_m'][common]-b['extra_m'][common]))))
        for lo,hi in [(0,100),(100,250),(250,500),(500,1000),(1000,2000),(2000,5001)]:
            ix=r&(b['after_m']>=lo)&(b['after_m']<hi)
            bins.append(dict(month=m,from_m=lo,below_m=hi,ridge=ix.sum(),end_any=(ix&(b['end_gkg']>0)).sum(),
                end001=(ix&(b['end_gkg']>=.01)).sum(),median_extra_m=np.median(b['extra_m'][ix]) if ix.any() else ''))
        for k,pair in enumerate(a['pair']):
            s=(j==k);ix=s&r
            summary_by_pair.append(dict(month=m,pair=int(pair),side='AB'[k%2],lat=a['lat'][k],lon=a['lon'][k],
               shared=s.sum(),n_ridge=ix.sum(),end_any=(ix&(b['end_gkg']>0)).sum(),end001=(ix&(b['end_gkg']>=.01)).sum(),
               median_after_m=np.median(b['after_m'][ix]) if ix.any() else '',median_extra_m=np.median(b['extra_m'][ix]) if ix.any() else '',
               n_net=(s&n).sum(),reformed=(s&n&(b['maxgap_m']>=100.-1.e-7)&(b['end_gkg']>=.01)).sum()))
        for k in np.flatnonzero(r):
            sample.append(dict(utc=str(a['utc'][t[k]])[:13],side='AB'[j[k]%2],**{key:val[k] for key,val in b.items()}))
        e,p=example(a,b,m);profile.extend(p);examples.extend(e)
        print(m,'done',flush=True)
    for k,values in [('summary',rows),('flags',geo),('sites',summary_by_pair),('ridge_events',sample),
                    ('profiles',profile),('examples',examples),('distance',bins),('sensitivity',sta)]:
        write(ROOT/(k+'.csv'),values)
if __name__=='__main__':main()
