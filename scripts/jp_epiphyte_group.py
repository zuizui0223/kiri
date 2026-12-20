"""GBIF feasibility only. No occurrence coordinates exported."""
import requests, re, time, json, csv, math, concurrent.futures as cf
from pathlib import Path
from collections import Counter
out=Path('audit')
out.mkdir(exist_ok=True)
taxa=['Usnea','Usnea diffracta','Barbella flagellifera','Barbella pendula','Hymenophyllaceae','Parmelia','Hypnum','Dryopteris','Meteoriaceae','Lejeuneaceae','Parmeliaceae','Alectoria','Bryoria']
import sys
index=int(sys.argv[1])
taxa=[[taxa[i] for i in indices] for indices in [[0,11,12,1],[2,3],[4],[8,9],[5],[6],[7],[10]]][index]
sets={}
records={}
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
    def page(off):
        d=get('occurrence/search',taxonKey=key,country='JP',year='1970,2025',hasCoordinate='true',hasGeospatialIssue='false',occurrenceStatus='PRESENT',limit=300,offset=off)
        return d
    d=page(0)
    print('COUNT',name,d['count'],flush=True)
    assert d['count']<=99900
    rows=d['results']
    with cf.ThreadPoolExecutor(5 if d["count"]>15000 else 2) as pages:
        for v in pages.map(page,range(300,d['count'],300)): rows.extend(v['results'])
    rows=list({r['key']:r for r in rows}.values())
    print('PAGE',name,len(rows),d['count'])
    assert abs(len(rows)-d['count'])<=max(2,d['count']*.005)
    print('BASIS',name,Counter(a.get('basisOfRecord') for a in rows),flush=True)
    data=[]
    for a in rows:
        if a.get('basisOfRecord') not in ('PRESERVED_SPECIMEN','HUMAN_OBSERVATION','OBSERVATION'): continue
        x,y=a['decimalLongitude'],a['decimalLatitude']

        u=a.get('coordinateUncertaintyInMeters')
        sub=' '.join(str(a.get(k,'')) for k in ('habitat','substrate','occurrenceRemarks','associatedTaxa'))
        wood=bool(re.search(r'樹幹|樹皮|樹上|樹枝|幹上|tree trunk|on bark|on branches|corticolous',sub,re.I))
        rock=bool(re.search(r'岩上|岩壁|岩面|on rock|saxicolous',sub,re.I))
        data.append((u,(int(x*100),int(y*100)),(int(x*2),int(y*2)),a['datasetKey'],a['year'],wood,rock,a.get('species','?')))
    records[name]=data
    table=[]
    for label,sel in [('all',data),('unknown',[r for r in data if r[0] is None]),('legacy',[r for r in data if r[0] is None or 0<r[0]<=1000])]+[(str(t),[r for r in data if r[0] and 0<r[0]<=t]) for t in [1000,100,20]]:
        sets[name,label]=({r[1] for r in sel},{r[2] for r in sel},{r[3] for r in sel},{(r[1],r[3]) for r in sel})
        table.append([name,key,label,len(sel),len(set(r[1] for r in sel)),len(set(r[2] for r in sel)),len(set(r[3] for r in sel)),len(set(r[1] for r in sel if r[4]>=2011)),sum(r[5] for r in sel),sum(r[6] for r in sel)])
    print('RESULT',json.dumps(table),flush=True)
    (out/(name+'.json')).write_text(json.dumps(dict(match=m,datasets=Counter(r[3] for r in data),species=Counter(r[7] for r in data)),ensure_ascii=False))
    return table
errors=[]
with cf.ThreadPoolExecutor(6) as pool,open(out/f'summary{index}.csv','w') as f:
    w=csv.writer(f)
    w.writerow('taxon,key,uncertainty_m,n,cells,blocks,datasets,recent_cells,wood_text,rock_text'.split(','))
    futures={pool.submit(run,n):n for n in taxa}
    for future in cf.as_completed(futures):
        try: w.writerows(future.result())
        except Exception as e:
            print('ERROR',futures[future],repr(e))
            errors.append(futures[future])
if errors: raise RuntimeError(errors)
import pandas as pd,numpy as np
s=pd.read_csv(next(Path('obs').rglob('annual24.csv.gz'))).groupby('station')[['lat','lon']].median()
outrows=[]
for label in ['1000','legacy','100']:
    groups=[['Usnea','Alectoria','Bryoria'],['Barbella flagellifera','Barbella pendula'],['Hymenophyllaceae'],['Meteoriaceae','Lejeuneaceae'],['Parmelia'],['Hypnum'],['Dryopteris'],['Parmeliaceae']]
    for scale in []:
        cells=[{(x//scale,y//scale) for n in group for x,y in sets[n,label][0]} for group in groups]
        print('GRID',label,scale,*map(len,cells),len(set.intersection(*cells[:3])),len(cells[0]&cells[2]&cells[3]))
    for i,group in enumerate(groups):
        if i!=index: continue
        pts={(x,y) for n in group for u,(x,y),_,_,yr,*rest in records[n] if yr<=2023 and ((u is None and label=='legacy') or (u and 0<u<=(100 if label=='100' else 1000)))}
        x,y=(np.array(sorted(pts)).reshape(-1,2).T+.5)/100
        for st,r in s.iterrows():
            dist=111.2*np.hypot((x-r.lon)*np.cos(np.radians(r.lat)),y-r.lat)
            for radius in [5,10,25,50]:
                outrows.append([st,label,i,radius,int((dist<=radius).sum())])
pd.DataFrame(outrows,columns=['station','label','group','radius','cells']).to_csv(out/f'counts{index}.csv',index=False)
