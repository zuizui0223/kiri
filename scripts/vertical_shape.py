"""Height distribution of area-averaged cloud fraction over specified windows."""
import csv
from pathlib import Path
import numpy as np

def write(path,rows):
    with path.open('w',newline='') as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        out.writeheader()
        out.writerows(rows)

def describe(h,cf):
    assert np.all(np.diff(h)==50) and np.all((cf>=0)&(cf<=1)) and cf.sum()>0
    z=np.arange(h[0],h[-1])+.5
    y=np.interp(z,h,cf)
    p=y/y.sum()
    q10,q90=np.interp([.1,.9],np.r_[0,p.cumsum()],np.arange(h[0],h[-1]+1))
    peak=h[np.argmax(cf)]
    band=np.convolve(p,np.ones(200),'valid')
    return dict(mean_cf=y.mean(),peak_m=peak,upper=int(peak==h[-1]),centroid_m=p@z,
                q10_m=q10,q90_m=q90,width80_m=q90-q10,share200=band.max(),
                band_start_m=h[0]+band.argmax(),top200=p[-200:].sum()),p

def overlap(p,q):
    return np.minimum(p,q).sum()

def run():
    out=Path('shape');out.mkdir(exist_ok=True)
    with open('diel/profiles.csv') as f:
        raw=list(csv.DictReader(f))
    stats=[];pairs=[];season=[]
    for tile,maxh in [('N38E138',1200),('N30E130',1950)]:
        for s in ['pooled','day','night','equal']:
            a={(int(x['month']),int(x['altitude_m'])):float(x['cf']) for x in raw if x['tile']==tile and x['stratum']==s}
            for top in range(1000,maxh+1,50):
                key=dict(tile=tile,stratum=s,top_m=top)
                h=np.arange(400,top+1,50)
                data={m:np.array([a[m,k] for k in h]) for m in range(1,13)}
                for name,months,days in [('DJF',[12,1,2],[31,31,28]),('JJA',[6,7,8],[30,31,31])]:
                    data[name]=np.average([data[m] for m in months],axis=0,weights=days)
                d={k:describe(h,v) for k,v in data.items()}
                stats.extend(dict(**key,period=k,**r) for k,(r,p) in d.items())
                gaps=[]
                for i in [12,1,2,'DJF']:
                    for j in (['JJA'] if i=='DJF' else [6,7,8]):
                        r,p=d[i];b,q=d[j]
                        gap=r['centroid_m']-b['centroid_m']
                        row=dict(**key,winter=i,summer=j,winter_cf=r['mean_cf'],summer_cf=b['mean_cf'],gap_m=gap,overlap=overlap(p,q))
                        pairs.append(row)
                        if i=='DJF':
                            season.append(dict(**row,min_pair_gap=min(gaps),max_pair_gap=max(gaps),
                                               winter_width=r['width80_m'],summer_width=b['width80_m'],
                                               winter_share=r['share200'],summer_share=b['share200']))
                        else:gaps.append(gap)
    for filename,rows in [('metrics',stats),('pairs',pairs),('seasons',season)]:write(out/(filename+'.csv'),rows)

if __name__=='__main__':run()
