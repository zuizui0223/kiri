"""Build an hourly station observation panel. Raw source flags are preserved, not inferred clouds."""
import argparse, calendar, collections, csv, datetime as dt, gzip, hashlib, itertools, json, re
from pathlib import Path

GOOD={'0','1','4','5'}
LOCAL_AUTO=set(range(30,36))
LOCAL_MANUAL=set(range(42,50))
WX_AUTO_PRECIP=set(range(50,90))
WX_MANUAL_PRECIP=set(range(50,91))
TOKEN=re.compile(r'([+-]?)(VC)?(MI|BC|PR|DR|BL|SH|TS|FZ)?((?:DZ|RA|SN|SG|IC|PL|GR|GS|UP|FG|BR|HZ|FU|DU|SA|SQ|FC|SS|DS|VA)+)$')
UTC=dt.timezone.utc
JST=dt.timezone(dt.timedelta(hours=9))
HOUR=dt.timedelta(hours=1)
LAG=600

def groups(row,prefix,n):
    return [row.get(prefix+str(i),'').split(',') for i in range(1,n+1)
            if row.get(prefix+str(i),'')]

def metar_tokens(row):
    if row.get('REPORT_TYPE') not in ('FM-15','FM-16','SAO','SAOSP'):
        return [],False
    raw=row.get('REM','')
    main=re.split(r'\s+(?:RMK|TEMPO|BECMG|NOSIG)\b|=',raw,maxsplit=1)[0]
    stamp=re.search(r'\b\d{6}Z\b',main)
    if stamp is None:
        return [],False
    tokens=[w for w in main[stamp.end():].split() if TOKEN.fullmatch(w)]
    return tokens,'NIL' not in main.split()

def interpret(row):
    v=row.get('VIS','').split(',')
    vis=int(v[0]) if len(v)>1 and v[0].isdigit() and int(v[0])!=999999 and v[1] in GOOD else None
    auto=groups(row,'AW',4); manual=groups(row,'MW',7)
    def valid(groups):
        return {int(k[0]) for k in groups if len(k)>1 and k[0].isdigit() and int(k[0])!=99 and k[1] in GOOD}
    aw,mw=valid(auto),valid(manual)
    wx_precip=bool(aw&WX_AUTO_PRECIP or mw&WX_MANUAL_PRECIP)
    tokens,metar=metar_tokens(row)
    ts=[TOKEN.fullmatch(w).groups() for w in tokens]
    fog_metar=any(not vc and desc in (None,'FZ','BC','PR','MI') and phen=='FG' for _,vc,desc,phen in ts)
    vicinity=any(vc and 'FG' in phen for _,vc,desc,phen in ts)
    wx_precip=wx_precip or any(not vc and any(x in phen for x in ('DZ','RA','SN','SG','IC','PL','GR','GS','UP')) for _,vc,desc,phen in ts)
    fog=bool(aw&LOCAL_AUTO or mw&LOCAL_MANUAL or fog_metar)
    recent=[]
    for x in groups(row,'AA',4):
        if len(x)>=4 and x[0]=='01' and x[1].isdigit() and x[1]!='9999' and x[3] in GOOD and x[2] not in {'3','4'}:
            recent.append(int(x[1])/10)
    p=recent[0] if recent and len(set(recent))==1 else None
    if vis is None: lab='unknown_visibility'
    elif vis>=1000 and (fog or vicinity): lab='unknown_fog_visibility_conflict'
    elif vis>=1000: lab='non_fog_visibility'
    elif fog: lab='fog_with_precipitation' if wx_precip else 'fog'
    elif wx_precip: lab='low_visibility_with_precipitation'
    else: lab='low_visibility_unknown_cause'
    return dict(visibility_m=vis,visibility_qc=v[1] if len(v)>1 else '',
                reported_fog=int(fog),reported_precip=int(wx_precip),weather_code_available=int(bool(aw or mw or metar)),
                aw_codes=';'.join(str(n) for n in sorted(aw)),mw_codes=';'.join(str(n) for n in sorted(mw)),
                metar_weather=' '.join(tokens),preceding_1h_precip_mm=p,label=lab)

def series(f, station,year, role):
    lo=dt.datetime(year,1,1,tzinfo=UTC)
    hi=dt.datetime(year+1,1,1,tzinfo=UTC)
    near=collections.defaultdict(list)
    for line in csv.DictReader(f):
        if line.get('STATION')!=station:raise ValueError('station mismatch')
        if line.get('REPORT_TYPE') not in ('FM-12','FM-15','FM-16','SAO','SAOSP'):continue
        obs=dt.datetime.fromisoformat(line['DATE']).replace(tzinfo=UTC)
        at=obs.replace(minute=0,second=0)+ (HOUR if obs.minute>=30 else dt.timedelta())
        if not lo<=at<hi or abs((obs-at).total_seconds())>LAG:continue
        near[at].append((obs,interpret(line),line.get('REPORT_TYPE'),line.get('LATITUDE'),line.get('LONGITUDE'),line.get('ELEVATION')))
    for i in range((hi-lo).days*24):
        at=lo+i*HOUR
        options=near[at]
        base=dict(station_id=station,role=role,time_utc=at.isoformat(),time_jst=at.astimezone(JST).isoformat(),candidate_reports=len(options),
                  observed_utc='',offset_seconds='',report_type='',latitude_archive='',longitude_archive='',elevation_archive_m='')
        if not options:
            yield {**base,'label':'no_report_within_10min'}
            continue
        ranked=sorted(options,key=lambda x:(abs((x[0]-at).total_seconds()),x[2]!='FM-15',x[0]))
        obs,val,typ,lat,lon,ele=ranked[0]
        # Never break an exact-time, exact-source disagreement in favour of fog or clear.
        peers=[x[1]['label'] for x in ranked if x[0]==obs and x[2]==typ]
        if len(set(peers))>1:
            val=val.copy();val['label']='unknown_conflicting_reports'
        yield dict(base,**val,observed_utc=obs.isoformat(),offset_seconds=int((obs-at).total_seconds()),
                   report_type=typ,latitude_archive=lat,longitude_archive=lon,elevation_archive_m=ele)

COLUMNS='station_id role time_utc time_jst observed_utc offset_seconds report_type candidate_reports latitude_archive longitude_archive elevation_archive_m label visibility_m visibility_qc reported_fog reported_precip weather_code_available aw_codes mw_codes metar_weather preceding_1h_precip_mm'.split()
def main():
    a=argparse.ArgumentParser();a.add_argument('--manifest',default='manifest.json');a.add_argument('--raw',default='raw');a.add_argument('--out',default='out');args=a.parse_args()
    manifest=json.loads(Path(args.manifest).read_text());out=Path(args.out);out.mkdir(exist_ok=True,parents=True)
    count=collections.Counter(); total=0
    with gzip.open(out/'kyushu_fog_station_hour_v0.1.csv.gz','wt',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,COLUMNS);w.writeheader()
        for m in manifest['input_files']:
            if m['status']!='available':continue
            st,yr=m['station'],m['year']
            fn=Path(args.raw)/f'{yr}-{st}.csv'
            if hashlib.sha256(fn.read_bytes()).hexdigest()!=m['sha256']:raise ValueError(f'checksum {st} {yr}')
            role='mountain' if st in ('47818099999','47821099999') else 'airport' if st in manifest['airports'].values() else 'inland'
            with fn.open(newline='') as inp:
                for row in series(inp,st,yr,role):
                    count[st,role,row['time_jst'][:7],row['time_jst'][11:13],row['label']]+=1
                    w.writerow(row);total+=1
    with (out/'kyushu_fog_support_v0.1.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['station_id','role','month_JST','hour_JST','label','n'])
        for k,n in sorted(count.items()):w.writerow([*k,n])
    by=collections.Counter();station=collections.Counter()
    for (st,role,mo,hr,lab),n in count.items():
        by[role,lab]+=n;station[st,lab]+=n
    print('total',total)
    for role in sorted({k[0] for k in by}):print(role, {k[1]:v for k,v in by.items() if k[0]==role})
    for st in ('47818099999','47821099999'):print(st,{k[1]:v for k,v in station.items() if k[0]==st})
    assert total==sum(count.values()) and any(v for (st,m),v in station.items() if m=='fog')
if __name__=='__main__':main()
