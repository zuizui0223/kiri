"""GBIF target group collection. No occurrence coordinates exported."""
import requests, re, time, json, csv, math, concurrent.futures as cf
from pathlib import Path
from collections import Counter
out=Path('audit')
out.mkdir(exist_ok=True)
taxa=['Hymenophyllaceae','Lepisorus','Pyrrosia','Dryopteris','Polystichum']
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
    if m['matchType']!='EXACT' and not (name=='Pyrrosia' and m['usageKey']==3229304 and m['canonicalName']==name and m['rank']=='GENUS' and m['family']=='Polypodiaceae' and m['status']=='ACCEPTED'): raise ValueError(str(m)[:350])
    key=m.get('acceptedUsageKey') or m['usageKey']
    rows=[]
    for off in range(0,99900,300):
        d=get('occurrence/search',taxonKey=key,country='JP',decimalLongitude='129,132',decimalLatitude='30,34',year='1970,2025',hasCoordinate='true',hasGeospatialIssue='false',occurrenceStatus='PRESENT',limit=300,offset=off)
        rows.extend(d['results'])
        if d['endOfRecords']: break
    print(name,len(rows),d["count"])
    print('BASIS',name,Counter(a.get('basisOfRecord') for a in rows),flush=True)
    data=[]
    for a in rows:
        if a.get('basisOfRecord') not in ('PRESERVED_SPECIMEN','HUMAN_OBSERVATION','OBSERVATION'): continue
        x,y=a['decimalLongitude'],a['decimalLatitude']
        if not (129<=x<132 and 30<=y<34): continue
        u=a.get('coordinateUncertaintyInMeters')
        sub=' '.join(str(a.get(k,'')) for k in ('habitat','substrate','occurrenceRemarks','fieldNotes','eventRemarks','identificationRemarks','associatedTaxa','dynamicProperties','locality','verbatimLocality','organismRemarks'))
        wood=bool(re.search(r'樹幹|樹皮|樹上|樹枝|幹上|木の幹|木の枝|樹の幹|枝上|生木に着生|tree trunk|on (?:a |the )?(?:tree|bark|branch)|corticolous|arboricolous',sub,re.I))
        rock=bool(re.search(r'岩上|岩壁|岩面|岩の上|岩に着生|岩の隙間|岩隙|岩裂|石上|石垣|on (?:a |the )?(?:rock|boulder|stone)|saxicolous|lithophyt|epilithic',sub,re.I))
        data.append((name,x,y,a["key"],a["basisOfRecord"],u,(int(x*100),int(y*100)),(int(x*2),int(y*2)),a['datasetKey'],a['year'],wood,rock,a.get('species','?')))

    return data
import pandas as pd
with cf.ThreadPoolExecutor(3) as pool:
    data=sum(pool.map(run,taxa),[])
df=pd.DataFrame(data,columns='taxon x y id basis u cell block dataset year wood rock species'.split()).drop_duplicates('id')
df=df[df.u.isna()|df.u.between(.001,1000)].copy()
df['precise']=df.u.notna()
df['cell']=df.cell.astype(str)
print(df.groupby('taxon').agg({'cell':'nunique','precise':'sum','wood':'sum'}))
df.to_csv('private.csv',index=False)
df.groupby(['taxon','dataset','basis']).size().to_csv('audit/sources.csv')

df['unit']=df.cell.map({c:i for i,c in enumerate(sorted(df.cell.unique()))})
old=pd.read_csv('input/records.csv.gz')
keys=['unit','taxon','basis','precise','dataset','year','species']
assert set(map(tuple,old[keys].values))==set(map(tuple,df[keys].values))
df.groupby('taxon')[['wood','rock']].sum().to_csv('audit/count.csv')
df.loc[df.wood|df.rock,['unit','taxon','wood','rock','species']].drop_duplicates().to_csv('audit/tag.csv',index=False)
print(df.groupby('taxon')[['wood','rock']].sum())
