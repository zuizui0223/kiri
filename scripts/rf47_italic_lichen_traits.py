"""RF47: exact species-level ITALIC name alignment and documented ecological traits.
Uses public APIs at <=3.5 requests/s. No inferred traits or coordinates.
"""
from pathlib import Path
from urllib.parse import quote
from concurrent.futures import ThreadPoolExecutor
import json,re,time,threading
import requests,pandas as pd,numpy as np
O=Path('rf47');O.mkdir(exist_ok=True)
BASE='https://italic.units.it/api/v1/'
lock=threading.Lock();last=0.;stop=threading.Event()
def call(endpoint,name):
    global last
    if stop.is_set():return None,'blocked'
    u=BASE+endpoint+'/'+quote(name,safe='')
    for attempt in range(3):
        with lock:
            delay=.30-(time.monotonic()-last)
            if delay>0:time.sleep(delay)
            last=time.monotonic()
        try:
            z=requests.get(u,headers={'Accept':'application/json','User-Agent':'Kiri scientific research trait alignment'},timeout=25)
            if z.status_code in (401,403):
                stop.set();return None,str(z.status_code)
            if z.status_code==429:
                time.sleep(max(10,int(z.headers.get('Retry-After','10'))));continue
            if z.status_code in (404,400,422):return None,str(z.status_code)
            if z.status_code>=500:time.sleep(attempt+1);continue
            z.raise_for_status();return z.json(),str(z.status_code)
        except (requests.RequestException,ValueError):time.sleep(attempt+1)
    return None,'failed'
def scalar(x):
    if isinstance(x,list) and len(x)==1:return scalar(x[0])
    return x
def norm(k):return re.sub('[^a-z0-9]','',k.lower())
def values(d,key):
    # look for named fields, not unlabelled text
    key=norm(key);out=[]
    def walk(x):
        if isinstance(x,dict):
            for k,v in x.items():
                if norm(k)==key:out.append(scalar(v))
                else:walk(v)
        elif isinstance(x,list):
            for v in x:walk(v)
    walk(d);return out
def one(d,key):
    v=values(d,key)
    a={json.dumps(x,sort_keys=True,ensure_ascii=False) for x in v if x is not None}
    return json.loads(next(iter(a))) if len(a)==1 else None
def canonical(x):
    if not isinstance(x,str):return None
    a=re.match(r'^([A-Z][A-Za-z-]+)\s+([a-z][a-z-]+)\b',x.strip())
    return '_'.join(a.groups()) if a else None
def align(name,d):
    match=one(d,'matched_name');accepted=one(d,'accepted_name');status=one(d,'status');score=one(d,'name_score')
    # Exact binomial, exact ITALIC match score (if supplied), explicitly accepted/synonym.
    # No fuzzy or infraspecific assignment from a species-only GBIF record.
    if canonical(match)!=name or canonical(accepted) is None:return None,'not_exact_species'
    if not isinstance(status,str) or status.lower() not in ('accepted','synonym'):return None,'ambiguous_status'
    if score is not None:
        try:
            if float(score)!=100:return None,'not_exact_score'
        except (ValueError,TypeError):return None,'unreadable_score'
    if re.search(r'\b(?:subsp|ssp|var|f|forma)\.',str(match)+' '+str(accepted),re.I):return None,'infraspecific'
    if status.lower()=='accepted' and canonical(accepted)!=name:return None,'accepted_name_mismatch'
    return accepted,status.lower()
def field(d,key):
    x=one(d,key)
    if x is not None:return x
    return None
def number(d,base,side):
    x=field(d,base+'_'+side)
    if x is None:
        parent=field(d,base)
        if isinstance(parent,dict):x=parent.get(side)
    try:
        x=float(x)
        return x if np.isfinite(x) and 1<=x<=5 else None
    except (ValueError,TypeError):return None
def as_text(x):
    if x is None:return ''
    return x if isinstance(x,str) else json.dumps(x,ensure_ascii=False,sort_keys=True)
def main():
    X=pd.read_csv('occ/regional_species_counts.csv')
    names=X.groupby('species')['size'].sum().sort_values(ascending=False).index.tolist()
    raw={};matches={};records=[]
    def task(name):
        d,status=call('match',name.replace('_',' '));accepted,why=align(name,d) if d is not None else (None,'request_failed')
        return name,d,status,accepted,why
    with ThreadPoolExecutor(4) as pool:
        for name,d,status,accepted,why in pool.map(task,names):
            raw[name]=d;matches[name]=(accepted,why,status)
    accepted_names=sorted({v[0] for v in matches.values() if v[0] is not None})
    eco={}
    with ThreadPoolExecutor(4) as pool:
        for name,(d,status) in zip(accepted_names,pool.map(lambda n:call('ecology-traits',n),accepted_names)):
            eco[name]=(d,status)
    for name,(accepted,why,match_status) in matches.items():
        d,status=eco.get(accepted,(None,'not_requested'))
        x=dict(species=name,accepted_name=accepted,match_decision=why,match_http=match_status,ecology_http=status)
        for fieldname in ['substrata','photobiont','growth_form','phytoclimatic_range','special_requirements_for_water','reproductive_strategy']:
            x[fieldname]=as_text(field(d,fieldname)) if d is not None else ''
        for base in ['aridity','solar_irradiation','ph_of_the_substrata','eutrophication']:
            for side in ['min','max']:x[base+'_'+side]=number(d,base,side) if d is not None else None
        records.append(x)
    A=pd.DataFrame(records)
    A.to_csv(O/'italic_species_traits.csv',index=False)
    # Retain API responses for audit of schema, including nonmatched names.
    (O/'italic_match_responses.json').write_text(json.dumps(raw,ensure_ascii=False))
    (O/'italic_ecology_responses.json').write_text(json.dumps(eco,ensure_ascii=False))
    M=X.merge(A,on='species',validate='m:1')
    known=M.aridity_min.notna()&M.aridity_max.notna()&(M.aridity_min<=M.aridity_max)
    P=M.photobiont.ne('')
    s=dict(product_modified=False,source='ITALIC 8.0 (University of Trieste), https://italic.units.it/?procedure=api',requested_species=len(names),exact_matches=int(A.accepted_name.notna().sum()),unique_accepted=len(accepted_names),ecology_http_counts=A.ecology_http.value_counts().to_dict(),aridity_species=int((A.aridity_min.notna()&A.aridity_max.notna()&(A.aridity_min<=A.aridity_max)).sum()),photobiont_species=int(A.photobiont.ne('').sum()),aridity_records=int(M.loc[known,'size'].sum()),aridity_grids=int(M.loc[known,'k'].nunique()),photobiont_records=int(M.loc[P,'size'].sum()),photobiont_grids=int(M.loc[P,'k'].nunique()),limits='Italian trait and habitat indicator values transferred only via exact species name/status, not direct fog physiology; dry/wet ordinal range can conflate humidity/fog/rain/water/seepage; no inferred traits for unmatched taxa.')
    (O/'decision.json').write_text(json.dumps(s,indent=2))
    print(json.dumps(s,indent=2),flush=True)
if __name__=='__main__':main()
