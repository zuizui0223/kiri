"""Build the 2019 high-station report supplement from the V0.40 decoded archives."""
import csv, gzip, json, statistics, sys
from pathlib import Path
from datetime import datetime, timezone, timedelta
from collections import Counter

def freq(rows):
    p=sum(r['fog']=='1.0' for r in rows)
    k=sum(r['fog']!='' for r in rows)
    n=len(rows)
    return dict(slots=n,known=k,positive=p,unknown=n-k,coverage=k/n if n else None,
                rate=p/k if k else None,lower=p/n if n else None,upper=(p+n-k)/n if n else None)

def runs(rows):
    def link(i):
        return 0<i<len(rows) and all(rows[j]['fog'] for j in (i-1,i)) and 30<=(rows[i]['t']-rows[i-1]['t']).total_seconds()/60<=90
    def edge(i,j):
        if j<0 or j>=len(rows): return 'year_boundary'
        if not rows[j]['fog']: return 'unknown'
        if not link(max(i,j)): return 'time_gap'
        return 'negative'
    out=[]
    i=0
    while i<len(rows):
        if rows[i]['fog']!='1.0':
            i+=1
            continue
        a=i
        while i+1<len(rows) and link(i+1) and rows[i+1]['fog']=='1.0': i+=1
        out.append(dict(first_utc=rows[a]['time'],last_utc=rows[i]['time'],first_slot=rows[a]['slot'],last_slot=rows[i]['slot'],reports=i-a+1,
                   span_min=(rows[i]['t']-rows[a]['t']).total_seconds()/60,
                   left=edge(a,a-1),right=edge(i,i+1)))
        i+=1
    return out

def write(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def build(src,out):
    out.mkdir(exist_ok=True,parents=True)
    sites=[]; months=[]; seq=[]; reasons=[]; geo=[]
    start=datetime(2019,1,1,tzinfo=timezone.utc)
    with gzip.open(src/'high-source-reference-v040/reference_sites.csv.gz','rt') as f:
        refs=list(csv.DictReader(f))
    assert len(set(x['STATION'] for x in refs))==len(refs)==48
    for x in refs:
        sid=x['STATION']
        paths=list(src.glob('high-source-labels-v040-*/decoded/'+sid+'_2019.csv.gz'))
        assert len(paths)==1
        with gzip.open(paths[0],'rt') as f: rows=list(csv.DictReader(f))
        assert len(rows)==8760
        for i,r in enumerate(rows):
            slot=start+timedelta(hours=i)
            assert datetime.fromisoformat(r['slot'])==slot and r['STATION']==sid and r['GHCN_ID']==x['GHCN_ID']
            assert r['fog'] in ('','0.0','1.0')
            r['month']=slot.month
            if r['fog']:
                r['t']=datetime.fromisoformat(r['time'])
                assert abs((r['t']-slot).total_seconds())<=1200
        ref=[r for r in rows if r['reference3h']=='True']
        a=freq(rows); b=freq(ref)
        for k,l in [('slots','ref_n'),('known','ref_known'),('positive','ref_fog')]:
            assert b[k]==int(x[l])
        ident=dict(station=sid,ghcn_id=x['GHCN_ID'],elevation_m=float(x['ELEVATION']),lon=float(x['LONGITUDE']),lat=float(x['LATITUDE']))
        assert ident['elevation_m']>=1500
        for why,n in Counter(r['unknown_reason'] for r in rows if not r['fog']).items():
            reasons.append(dict(station=sid,reason=why,count=n))
        mm=[]
        for m in range(1,13):
            mr=freq([r for r in rows if r['month']==m])
            mm.append(mr)
            months.append(dict(station=sid,month_utc=m,**mr,**{'ref_'+k:v for k,v in freq([r for r in ref if r['month']==m]).items()}))
        ok=a['coverage']>=.7 and sum(z['coverage']>=.5 for z in mm)>=10
        rr=runs(rows)
        assert sum(v['reports'] for v in rr)==a['positive']==sum(z['positive'] for z in mm)
        seq.extend(dict(station=sid,**v) for v in rr)
        vv=[float(r['visibility_m']) for r in rows if r['fog']=='1.0' and r['visibility_m']]
        assert all(0<=v<100000 for v in vv)
        joint=[v for v in rr if v['left']==v['right']=='negative']
        rec=dict(**ident,**a,hourly_supported=ok,upstream_eligible=x['label_eligible']=='True',
            **{'ref_'+k:v for k,v in b.items()},sequences=len(rr),multi=sum(v['reports']>=2 for v in rr),
            bracketed=len(joint),max_span_min=max((v['span_min'] for v in rr),default=None),
            max_bracketed_span_min=max((v['span_min'] for v in joint),default=None),
            vis_n=len(vv),vis_zero=vv.count(0),median_vis_m=statistics.median(vv) if vv else None,vis_lt_200=sum(v<200 for v in vv))
        sites.append(rec)
        geo.append(dict(type='Feature',geometry=dict(type='Point',coordinates=[rec['lon'],rec['lat']]),properties=rec))
    for name,data in [('stations',sites),('monthly',months),('sequences',seq),('missing',reasons)]:
        write(out/(name+'.csv'),data)
    (out/'stations.geojson').write_text(json.dumps(dict(type='FeatureCollection',features=geo),allow_nan=False))
    groups={}
    for g in ('all','hourly_supported','upstream_eligible'):
        sub=[s for s in sites if g=='all' or s[g]]
        groups[g]=dict(stations=len(sub),positive_sites=sum(s['positive']>0 for s in sub),no_known=sum(not s['known'] for s in sub),
            **{k:sum(s[k] for s in sub) for k in ('slots','known','positive','unknown','ref_slots','ref_known','ref_positive','sequences','multi','bracketed','vis_n','vis_zero','vis_lt_200')})
    (out/'summary.json').write_text(json.dumps(groups,indent=2))
    sensitivity=[]
    for s in sites:
        if not s['hourly_supported']: continue
        for subset in ('all','bracketed'):
            rr=[r for r in seq if r['station']==s['station'] and
                (subset=='all' or r['left']==r['right']=='negative')]
            counts=[sum(any((datetime.fromisoformat(r['first_slot']).hour+j)%3==offset
                         for j in range(r['reports'])) for r in rr) for offset in range(3)]
            sensitivity.append(dict(station=s['station'],ghcn_id=s['ghcn_id'],subset=subset,
                sequences=len(rr),single=sum(r['reports']==1 for r in rr),
                span_ge_6h=sum(r['span_min']>=360 for r in rr),
                **{'hit_utc_mod3_'+str(i):n for i,n in enumerate(counts)}))
    write(out/'cadence.csv',sensitivity)
    return groups

if __name__=='__main__':
    print(build(Path(sys.argv[1]),Path(sys.argv[2])))
