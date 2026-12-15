"""2019 report transitions, restricted permutation and partial identification."""
import csv, gzip, json, random, sys
from collections import defaultdict, Counter
from datetime import datetime, timezone, timedelta
from pathlib import Path

def rate(x,n):
    return x/n if n else None

def summary(c):
    out={}
    for a,name in [('0','onset'),('1','persistence')]:
        yes,no,u=[c[a+b] for b in '10?']
        out.update({name+'_yes':yes,name+'_no':no,name+'_unresolved':u,
                    name:rate(yes,yes+no),name+'_lo':rate(yes,yes+no+u),
                    name+'_hi':rate(yes+u,yes+no+u)})
    return out

def transitions(y,t,lo=30,hi=90):
    pairs=[]; count=Counter()
    for i,a in enumerate(y[:-1]):
        if a=='?': continue
        b=y[i+1]
        if b!='?' and lo*60<=(t[i+1]-t[i]).total_seconds()<=hi*60:
            pairs.append(i)
        else: b='?'
        count[a+b]+=1
    return count,pairs

def permute(y,slots,edges,rng,n=999,local=False):
    pools=defaultdict(list)
    for i,v in enumerate(y):
        if v!='?': pools[(i//6 if local else (slots[i].month,slots[i].hour))].append(i)
    groups=[(ids,sum(y[i]=='1' for i in ids)) for ids in pools.values()]
    groups=[(ids,k) for ids,k in groups if k]
    sims=[]
    for _ in range(n):
        pos={i for ids,k in groups for i in rng.sample(ids,k)}
        sims.append(sum(i in edges and i+1 in pos for i in pos))
    return sims

def compare(observed,sims):
    s=sorted(sims)
    return dict(observed_11=observed,expected_11=sum(s)/len(s),null025=s[int(.025*len(s))],
                null975=s[int(.975*len(s))],p_upper=(1+sum(x>=observed for x in s))/(len(s)+1))

def write(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def build(root,out):
    out.mkdir(parents=True,exist_ok=True)
    slots=[datetime(2019,1,1,tzinfo=timezone.utc)+timedelta(hours=i) for i in range(8760)]
    with (root/'results/stations.csv').open() as f: sites=list(csv.DictReader(f))
    assert len({s['station'] for s in sites})==len(sites)==48
    counts={}; sims={}; local_sims={}; annual=[]; monthly=[]; checks=[]; geo=[]
    for s in sites:
        sid=s['station']
        path,=(root/'src').glob('*/decoded/'+sid+'_2019.csv.gz')
        with gzip.open(path,'rt') as f: rows=list(csv.DictReader(f))
        assert len(rows)==8760 and all(r['STATION']==sid and r['GHCN_ID']==s['ghcn_id'] and datetime.fromisoformat(r['slot'])==slots[i] for i,r in enumerate(rows))
        y=[{'0.0':'0','1.0':'1','':'?'}[r['fog']] for r in rows]
        t=[datetime.fromisoformat(r['time']) if y[i]!='?' else None for i,r in enumerate(rows)]
        assert y.count('1')==int(s['positive']) and y.count('?')==int(s['unknown'])
        c,edges=transitions(y,t)
        assert c['11']==y.count('1')-int(s['sequences'])
        assert sum(c.values())==int(s['known'])-int(y[-1]!='?')
        counts[sid]=[c,transitions(y,t,45,75)[0],transitions(y,t,60,60)[0]]
        meta=dict(station=sid,ghcn_id=s['ghcn_id'],elevation_m=float(s['elevation_m']),lon=float(s['lon']),lat=float(s['lat']),
                  supported=s['hourly_supported']=='True',known=int(s['known']),positive=int(s['positive']),frequency=rate(y.count('1'),int(s['known'])))
        annual.append(dict(**meta,**summary(c)))
        geo.append(dict(type='Feature',geometry=dict(type='Point',coordinates=[meta['lon'],meta['lat']]),properties=annual[-1]))
        bymonth=defaultdict(Counter)
        valid=set(edges)
        for i,a in enumerate(y[:-1]):
            if a!='?': bymonth[slots[i].month][a+(y[i+1] if i in valid else '?')]+=1
        for m in range(1,13):
            monthly.append(dict(station=sid,ghcn_id=s['ghcn_id'],month_utc=m,**summary(bymonth[m])))
        if meta['supported']:
            sims[sid]=permute(y,slots,valid,random.Random(2019+int(sid)))
            local_sims[sid]=permute(y,slots,valid,random.Random(2020+int(sid)),local=True)
            for design,ref in [('month_hour',sims),('six_hour',local_sims)]:
                checks.append(dict(design=design,station=sid,ghcn_id=s['ghcn_id'],**compare(c['11'],ref[sid])))
    assert len(sims)==13
    largest=max((s for s in annual if s['supported']),key=lambda s:s['positive'])['station']
    pooled=[]
    for omit in [None,*sims]:
        ids=[i for i in sims if i!=omit]
        for j,window in enumerate(['30-90','45-75','60']):
            c=sum((counts[i][j] for i in ids),Counter())
            pooled.append(dict(omit=omit,window_min=window,**summary(c)))
        if omit in (None,largest):
            for design,ref in [('month_hour',sims),('six_hour',local_sims)]:
                checks.append(dict(design=design,station='all13' if omit is None else 'without_largest',ghcn_id='',
               **compare(sum(counts[i][0]['11'] for i in ids),[sum(v) for v in zip(*(ref[i] for i in ids))])))
    for file,rows in [('annual',annual),('monthly',monthly),('sensitivity',pooled),('null',checks)]:
        write(out/(file+'.csv'),rows)
    (out/'transitions.geojson').write_text(json.dumps(dict(type='FeatureCollection',features=geo),allow_nan=False))
    print(pooled[0], checks[-2:])
if __name__=='__main__':
    build(Path(sys.argv[1]),Path(sys.argv[2]))
