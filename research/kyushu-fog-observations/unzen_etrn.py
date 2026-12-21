"""JMA ETRN Unzendake targeted wet-weather audit, not a representative sample."""
import collections,csv,datetime as dt,gzip,hashlib,html,json,re,threading,time,urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE='https://www.data.jma.go.jp/stats/etrn/view/hourly_s1.php?prec_no=84&block_no=47818&view=a1'
JST=dt.timezone(dt.timedelta(hours=9))
UTC=dt.timezone.utc
LOCK=threading.Lock()
NEXT=0.
def cells(s):
    p=s.split('<img')[0]
    txt=html.unescape(re.sub('<[^>]*>','',p)).strip()
    alt=re.search(r'\balt=["\']([^"\']*)["\']',s)
    return txt or (html.unescape(alt[1]) if alt else '')
def number(s):
    return float(s) if re.fullmatch(r'\d+(?:\.\d+)?',s) else None
def parse(data,d):
    text=data.decode('utf-8')
    if '雲仙岳' not in text: raise ValueError('station header')
    t=re.search(r'<table\b[^>]*\bid=["\']tablefix1["\'][^>]*>(.*?)</table>',text,re.S)
    if not t:raise ValueError('missing hourly table')
    head=re.findall(r'<th\b[^>]*>(.*?)</th>',t[1],re.S)
    prefix=[cells(s) for s in head[:14]]
    if not (prefix[0]=='時' and prefix[2].startswith('降水量') and '天気' in prefix and any(x.startswith('視程') for x in prefix)):
        raise ValueError(f'unexpected hourly header: {prefix}')
    out=[]
    for row in re.findall(r'<tr\b[^>]*>(.*?)</tr>',t[1],re.S):
        cols=[cells(s) for s in re.findall(r'<td\b[^>]*>(.*?)</td>',row,re.S)]
        if not cols:continue
        if len(cols)!=17 or not cols[0].isdigit():raise ValueError('unexpected hourly row')
        hour=int(cols[0])
        at=dt.datetime.combine(d,dt.time(),JST)+dt.timedelta(hours=hour)
        p,v=number(cols[3]),number(cols[16]); wx=cols[14]
        if wx=='霧' and v is not None and v<1:label='fog'
        elif wx=='霧':label='unknown_fog_visibility_conflict'
        elif v is None:label='unknown_visibility'
        elif v>=1:label='non_fog_visibility'
        elif any(s in wx for s in ('雨','雪','みぞれ','あられ','ひょう')):label='low_visibility_with_precipitation'
        else:label='low_visibility_unknown_cause'
        out.append(dict(station_jma='47818',table_day=str(d),table_hour=hour,
                        time_jst=at.isoformat(),time_utc=at.astimezone(UTC).isoformat(),jma_visibility_km=v,
                        jma_visibility_raw=cols[16],jma_precip_preceding_hour_mm=p,jma_precip_raw=cols[3],
                        jma_weather=wx,jma_label=label))
    if len(out)!=24:raise ValueError('not a full 24-row table')
    return out
def retrieve(d):
    global NEXT
    uri=f'{BASE}&year={d.year}&month={d.month}&day={d.day}'
    for k in range(3):
        try:
            with LOCK:
                now=time.monotonic();time.sleep(max(0,NEXT-now));NEXT=time.monotonic()+.8
            with urllib.request.urlopen(uri,timeout=11) as f:data=f.read()
            return d,uri,parse(data,d),hashlib.sha256(data).hexdigest(),None
        except Exception as ex:
            if k==2:return d,uri,[],None,str(ex)
            time.sleep(k+1)
def main():
    tab=Path('out/kyushu_fog_station_hour_v0.1.csv.gz')
    obs={}
    with gzip.open(tab,'rt',encoding='utf-8') as f:
        for r in csv.DictReader(f):
            if r['station_id']=='47818099999' and r['time_jst'].startswith('2024-'):
                obs[r['time_jst']]=r
    days=collections.defaultdict(set)
    for r in obs.values():
        if r['label'] in ('fog','fog_with_precipitation'):
            t=dt.datetime.fromisoformat(r['time_jst'])
            days[(t-dt.timedelta(minutes=1)).date()].add('NOAA_fog_day')
    for m in range(1,13):days[dt.date(2024,m,15)].add('calendar_check_day')
    out=[]; audit=[]
    with ThreadPoolExecutor(4) as pool:
        for day,url,rows,sha,error in pool.map(retrieve,sorted(days)):
            reason=';'.join(sorted(days[day]))
            audit.append(dict(day=str(day),reason=reason,url=url,rows=len(rows),sha256=sha,error=error))
            for x in rows:
                n=obs.get(x['time_jst'],{})
                x.update(date_selection=reason,noaa_label=n.get('label'),noaa_visibility_m=n.get('visibility_m'),
                         noaa_observed_utc=n.get('observed_utc'),source_url=url)
            out+=rows
    Path('out/unzen_jma_targeted_2024_sources.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2))
    if not out:raise RuntimeError('no verified ETRN rows')
    with open('out/unzen_jma_targeted_2024.csv','w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,out[0]);w.writeheader();w.writerows(out)
    assert len({x['time_jst'] for x in out})==len(out)
    pairs=collections.Counter((x['noaa_label'],x['jma_label']) for x in out if x['noaa_label'])
    f=[x for x in out if x['jma_label']=='fog']
    print('days',len(days),'successful',sum(x['rows']==24 for x in audit),'hours',len(out),'jma fog',len(f))
    print('fog with preceding hour p > 0',sum((x['jma_precip_preceding_hour_mm'] or 0)>0 for x in f),'fog with missing p',sum(x['jma_precip_preceding_hour_mm'] is None for x in f))
    print('NOAA fog -> JMA',[(k[1],v) for k,v in pairs.items() if k[0]=='fog'])
if __name__=='__main__':main()
