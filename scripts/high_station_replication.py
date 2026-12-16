"""Reapply the 2019 hourly design to separate 2025 high stations."""
import csv,gzip,sys,random,json
from pathlib import Path
from datetime import datetime,timedelta,timezone
from collections import Counter
from scripts.high_station_transitions import transitions,summary,permute,compare,write,rate
from scripts.mountain_station_reports import runs

def build(root,out):
    out.mkdir(exist_ok=True,parents=True)
    with gzip.open(root/'src/ghcnh-temporal-reference-v037/reference_sites.csv.gz','rt') as f: refs=list(csv.DictReader(f))
    with (root/'transition/annual.csv').open() as f: old=list(csv.DictReader(f))
    assert len(refs)==501 and len(old)==48
    for a,b in [('STATION','station'),('GHCN_ID','ghcn_id')]:
        assert not {x[a] for x in refs}&{x[b] for x in old}
    slots=[datetime(2025,1,1,tzinfo=timezone.utc)+timedelta(hours=i) for i in range(8760)]
    missing=[]; sites=[]; sims={}; counts={}; checks=[]; pooled=[]; sequences=[]
    for x in refs:
        if float(x['ELEVATION'])<1500:continue
        sid=x['STATION']
        path,=(root/'src').glob('ghcnh-temporal-labels-*/decoded/'+sid+'_2025.csv.gz')
        with gzip.open(path,'rt') as f: rows=list(csv.DictReader(f))
        assert len(rows)==8760 and all(r['STATION']==sid and r['GHCN_ID']==x['GHCN_ID'] and datetime.fromisoformat(r['slot'])==slots[i] for i,r in enumerate(rows))
        y=[{'0.0':'0','1.0':'1','':'?'}[r['fog']] for r in rows]
        t=[datetime.fromisoformat(r['time']) if y[i]!='?' else None for i,r in enumerate(rows)]
        for i,r in enumerate(rows):r['t']=t[i]
        ref=[y[i] for i,r in enumerate(rows) if r['reference']=='True']
        assert (len(ref),len(ref)-ref.count('?'),ref.count('1'))==tuple(int(x[k]) for k in ['ref_n','ref_known','ref_fog'])
        total=Counter(v.month for v in slots)
        known=Counter(slots[i].month for i,v in enumerate(y) if v!='?')
        k=sum(known.values())
        ok=k>=.7*8760 and sum(known[m]>=.5*total[m] for m in total)>=10
        c,edges=transitions(y,t)
        rr=runs(rows)
        assert c['11']==y.count('1')-len(rr) and sum(c.values())==k-int(y[-1]!='?')
        rec=dict(station=sid,ghcn_id=x['GHCN_ID'],elevation_m=float(x['ELEVATION']),lon=float(x['LONGITUDE']),lat=float(x['LATITUDE']),supported=ok,night_ref_ok=x['ref_ok']=='True',known=k,positive=y.count('1'),frequency=rate(y.count('1'),k),**summary(c),sequences=len(rr),single=sum(r['reports']==1 for r in rr),span6=sum(r['span_min']>=360 for r in rr))
        sites.append(rec)
        if not ok:continue
        for prior in ['0','1']:
            why=Counter(rows[i+1]['unknown_reason'] if y[i+1]=='?' else 'clock_gap' for i in range(8759) if y[i]==prior and (y[i+1]=='?' or not 1800<=(t[i+1]-t[i]).total_seconds()<=5400))
            assert sum(why.values())==c[prior+'?']
            missing.extend(dict(station=sid,prior=prior,reason=a,n=b) for a,b in why.items())
        counts[sid]=[c,transitions(y,t,45,75)[0],transitions(y,t,60,60)[0]]
        sequences.extend(dict(station=sid,**r) for r in rr)
        sims[sid]=[]
        for j,design in enumerate(['month_hour','six_hour']):
            z=permute(y,slots,set(edges),random.Random(2025+j+int(sid)),local=bool(j)) if '1' in y else [0]*999
            sims[sid].append(z)
            checks.append(dict(group=sid,design=design,**compare(c['11'],z)))
    assert len(sites)==len(set(x['station'] for x in sites))==180
    top=max((x for x in sites if x['supported']), key=lambda x:x['positive'])['station']
    groups={'all':list(sims),'exclude_max':[i for i in sims if i!=top],
            'both_designs':[x['station'] for x in sites if x['supported'] and x['night_ref_ok']]}
    ranked=sorted([x for x in sites if x['supported']],key=lambda x:-x['positive'])
    groups['exclude_top4']=[x['station'] for x in ranked[4:]]
    cadence=[]
    for group,ids in groups.items():
        for j,window in enumerate(['30-90','45-75','60']):
            c=sum((counts[i][j] for i in ids),Counter())
            pooled.append(dict(group=group,stations=len(ids),window=window,**summary(c)))
            if j:continue
            for d,design in enumerate(['month_hour','six_hour']):
                checks.append(dict(group=group,design=design,**compare(c['11'],[sum(v) for v in zip(*(sims[i][d] for i in ids))])))
        for subset in ['all','bracketed']:
            rr=[r for r in sequences if r['station'] in ids and (subset=='all' or r['left']==r['right']=='negative')]
            hits=[sum((offset-datetime.fromisoformat(r['first_slot']).hour)%3<r['reports'] for r in rr) for offset in range(3)]
            cadence.append(dict(group=group,subset=subset,sequences=len(rr),single=sum(r['reports']==1 for r in rr),span6=sum(r['span_min']>=360 for r in rr),hit0=hits[0],hit1=hits[1],hit2=hits[2]))
    for name,data in [('missing',missing),('sites',sites),('sequences',sequences),('null',checks),('pooled',pooled),('cadence',cadence)]:write(out/(name+'.csv'),data)
    (out/'sites.geojson').write_text(json.dumps(dict(type='FeatureCollection',features=[dict(type='Feature',properties=r,geometry=dict(type='Point',coordinates=[r['lon'],r['lat']])) for r in sites]),allow_nan=False))
    print(pooled[-3],checks[-2:],cadence[-2:])
if __name__=='__main__':build(Path(sys.argv[1]),Path(sys.argv[2]))
