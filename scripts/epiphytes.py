"""GBIF feasibility only. No occurrence coordinates exported."""
import requests, re, time, json, csv, math, concurrent.futures as cf
from pathlib import Path
from collections import Counter
out=Path('audit')
out.mkdir(exist_ok=True)
taxa=['Usnea','Usnea diffracta','Barbella flagellifera','Barbella pendula','Hymenophyllaceae','Parmelia','Hypnum','Dryopteris','Meteoriaceae','Lejeuneaceae','Parmeliaceae','Alectoria','Bryoria']
sets={}
def get(route,**params):
    for i in range(5):
        try:
            r=requests.get('https://api.gbif.org/v1/'+route,params=params,timeout=40)
            r.raise_for_status()
            return r.json()
        except Exception:
            if i==4: raise
            time.sleep(2**i)
def run(name):
    m=get('species/match',name=name,kingdom='Fungi' if name.startswith(('Usnea','Parmelia','Alectoria','Bryoria')) else 'Plantae')
    print('MATCH',name,m.get('scientificName'),m.get('matchType'),m.get('status'),flush=True)
    if m['matchType']!='EXACT': raise ValueError(str(m)[:350])
    key=m.get('acceptedUsageKey') or m['usageKey']
    rows=[]
    for off in range(0,99900,300):
        d=get('occurrence/search',taxonKey=key,country='JP',decimalLongitude='129,132',decimalLatitude='30,34',year='1970,2025',hasCoordinate='true',hasGeospatialIssue='false',occurrenceStatus='PRESENT',limit=300,offset=off)
        rows.extend(d['results'])
        if d['endOfRecords']: break
    assert len(rows)==d['count']
    print('BASIS',name,Counter(a.get('basisOfRecord') for a in rows),flush=True)
    data=[]
    for a in rows:
        if a.get('basisOfRecord') not in ('PRESERVED_SPECIMEN','HUMAN_OBSERVATION','OBSERVATION'): continue
        x,y=a['decimalLongitude'],a['decimalLatitude']
        if not (129<=x<132 and 30<=y<34): continue
        u=a.get('coordinateUncertaintyInMeters')
        sub=' '.join(str(a.get(k,'')) for k in ('habitat','substrate','occurrenceRemarks','associatedTaxa'))
        wood=bool(re.search(r'樹幹|樹皮|樹上|樹枝|幹上|tree trunk|on bark|on branches|corticolous',sub,re.I))
        rock=bool(re.search(r'岩上|岩壁|岩面|on rock|saxicolous',sub,re.I))
        data.append((u,(int(x*100),int(y*100)),(int(x*2),int(y*2)),a['datasetKey'],a['year'],wood,rock,a.get('species','?')))
    table=[]
    for label,sel in [('all',data),('unknown',[r for r in data if r[0] is None]),('legacy',[r for r in data if r[0] is None or 0<r[0]<=1000])]+[(str(t),[r for r in data if r[0] and 0<r[0]<=t]) for t in [1000,100,20]]:
        sets[name,label]=({r[1] for r in sel},{r[2] for r in sel},{r[3] for r in sel},{(r[1],r[3]) for r in sel})
        table.append([name,key,label,len(sel),len(set(r[1] for r in sel)),len(set(r[2] for r in sel)),len(set(r[3] for r in sel)),len(set(r[1] for r in sel if r[4]>=2011)),sum(r[5] for r in sel),sum(r[6] for r in sel)])
    print('RESULT',json.dumps(table),flush=True)
    (out/(name+'.json')).write_text(json.dumps(dict(match=m,datasets=Counter(r[3] for r in data),species=Counter(r[7] for r in data)),ensure_ascii=False))
    return table
errors=[]
with cf.ThreadPoolExecutor(3) as pool,open(out/'summary.csv','w') as f:
    w=csv.writer(f)
    w.writerow('taxon,key,uncertainty_m,n,cells,blocks,datasets,recent_cells,wood_text,rock_text'.split(','))
    futures={pool.submit(run,n):n for n in taxa}
    for future in cf.as_completed(futures):
        try: w.writerows(future.result())
        except Exception as e:
            print('ERROR',futures[future],repr(e))
            errors.append(futures[future])
if errors: raise RuntimeError(errors)
for label in ['legacy','1000','100']:
    print('OVERLAP',label,flush=True)
    for a,b in [('Usnea','Parmelia'),('Barbella flagellifera','Hypnum'),('Barbella pendula','Hypnum'),('Hymenophyllaceae','Dryopteris'),('Usnea','Hymenophyllaceae'),('Barbella flagellifera','Hymenophyllaceae'),('Barbella pendula','Hymenophyllaceae')]:
        x,y=sets[a,label],sets[b,label]
        print('PAIR',label,a,b,*[len(i&j) for i,j in zip(x,y)],flush=True)
