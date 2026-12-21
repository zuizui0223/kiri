"""Bounded camera/visibility support audit. No images or camera labels exported."""
import argparse, csv, hashlib, html as markup, io, json, math, re, tarfile
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

JST = timezone(timedelta(hours=9))
CAMS = {50201:'502_8200C350',50202:'502_8200C3B4',50203:'502_8200D2F0',
        50301:'503_8200C418',50302:'503_8200D354',50401:'504_8200C544',50402:'504_8200D7A0'}
PAIRS = [(50201,50202),(50202,50203),(50201,50203),(50301,50302),(50401,50402)]
STATIONS = {503:(86,'47821'),504:(84,'47818')}

def shot(row):
    return datetime.strptime(row['shot'],'%Y%m%d%H%M%S').replace(tzinfo=JST)

def parse_vis(s):
    s=s.strip()
    return float(s) if re.fullmatch(r'[0-9]+(?:\.[0-9]+)?',s) else None

def observed_target(km,dz,vis,weather):
    if km is None or dz is None or vis is None or km>0.25 or abs(dz)>50:
        return None
    fog=weather.strip()=='霧'
    if vis<1 and fog:
        return 'fog'
    if vis>=1 and not fog and weather.strip() not in ('','///','--') and '霧' not in weather:
        return 'non_fog'
    return None

def closest(t,obs):
    if not obs:
        return None
    k=min(obs,key=lambda x:(abs(x-t),x))
    dt=(t-k).total_seconds()/60
    return (k,dt,obs[k]) if abs(dt)<=10 else None

def pair_frames(rows,a,b):
    left=sorted((shot(r),r) for r in rows if r['vc']==a and r['status']=='ok')
    right=sorted((shot(r),r) for r in rows if r['vc']==b and r['status']=='ok')
    pairs=[]
    for t,r in left:
        choices=[(abs((u-t).total_seconds()),i,u,s) for i,(u,s) in enumerate(right)
                 if t.strftime('%Y%m%d%H%M')[:11]==u.strftime('%Y%m%d%H%M')[:11]
                 and abs((u-t).total_seconds())<=240]
        if not choices: continue
        dt,i,u,s=min(choices,key=lambda z:(z[0],z[2]))
        right.pop(i)
        pairs.append(dict(camera_a=a,camera_b=b,shot_a=r['shot'],shot_b=s['shot'],
                          gap_sec=dt,both_jpeg=r['jpeg'] and s['jpeg'],
                          daylight=8<=t.hour<16 and 8<=u.hour<16,
                          archive_a=r.get('archive'),archive_b=s.get('archive'),
                          jpeg_a=r.get('jpeg_path'),jpeg_b=s.get('jpeg_path'),
                          camera_label='unreviewed'))
    return pairs

def read_archives(root):
    samples={}
    audit=[]
    for path in sorted(root.glob('*.tar')):
        with tarfile.open(path,'r:*') as arc:
            names={m.name.removeprefix('./'):m for m in arc.getmembers() if m.isfile()}
            added=0
            for name,m in names.items():
                if not re.fullmatch(r'metrics_[0-9T]+\.csv',name): continue
                for r in csv.DictReader(io.TextIOWrapper(arc.extractfile(m),encoding='utf-8')):
                    if not (r.get('vc') or '').isdigit(): continue
                    vc=int(r['vc'])
                    t=r.get('shot') or ''
                    if vc not in CAMS or not re.fullmatch(r'[0-9]{14}',t): continue
                    cam=r.get('cam')
                    jpg=f'img/{cam}/{t[:8]}/{t}.jpg'
                    row=dict(vc=vc,shot=t,status=r.get('status'),jpeg=jpg in names,
                             jpeg_path=jpg if jpg in names else None,archive=path.name,
                             viewpoint_verified=cam==CAMS[vc] and vc!=50402)
                    key=(vc,t)
                    if key not in samples or (row['jpeg'],row['status']=='ok')>(samples[key]['jpeg'],samples[key]['status']=='ok'):
                        samples[key]=row
                    added+=1
            audit.append(dict(name=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),pilot_rows=added))
    return list(samples.values()),audit

def cell(s):
    tag=re.search(r'<img[^>]*\balt=["\']([^"\']*)["\']',s,re.I)
    return markup.unescape(re.sub(r'<[^>]*>','',s)).strip() or (markup.unescape(tag[1]) if tag else '')

def parse_jma(text,day,station_name):
    t=re.search(r'<table\b[^>]*\bid=["\']tablefix1["\'][^>]*>(.*?)</table>',text,re.S)
    if not t:
        return {},'no_hourly_table'
    if station_name not in text:
        return {},'station_header_mismatch'
    heads=[cell(x) for x in re.findall(r'<th\b[^>]*>(.*?)</th>',t[1],re.S)]
    if not heads or heads[0]!='時' or '天気' not in heads or not any('視程' in h for h in heads):
        return {},'visibility_weather_column_absent'
    rows={}
    for tr in re.findall(r'<tr\b[^>]*>(.*?)</tr>',t[1],re.S):
        cells=[cell(x) for x in re.findall(r'<td\b[^>]*>(.*?)</td>',tr,re.S)]
        if not cells: continue
        if len(cells)!=17 or not cells[0].isdigit() or not 1<=int(cells[0])<=24:
            return {},'unexpected_hourly_row_schema'
        vis=parse_vis(cells[16])
        if vis is not None:
            stamp=datetime(day.year,day.month,day.day,tzinfo=JST)+timedelta(hours=int(cells[0]))
            rows[stamp]=(vis,cells[14])
    return rows,'ok' if rows else 'no_numeric_visibility'

def fetch_obs(day,station):
    import requests
    prec,block=station
    prefix=f'https://www.data.jma.go.jp/stats/etrn/view/hourly_s1.php?prec_no={prec}&block_no={block}'
    attempts=[]
    for view in ('a1','h0'):
        url=f'{prefix}&view={view}&year={day.year}&month={day.month}&day={day.day}'
        info=dict(url=url)
        rows={}
        try:
            resp=requests.get(url,timeout=18,headers={'User-Agent':'kiri-research-fog/0.1 (github.com/zuizui0223/kiri)'})
            info.update(http=resp.status_code,sha256=hashlib.sha256(resp.content).hexdigest())
            resp.raise_for_status()
            text=resp.content.decode('utf-8','replace')
            title=re.search(r'<title[^>]*>(.*?)</title>',text,re.S)
            info['title']=cell(title[1]) if title else ''
            rows,status=parse_jma(text,day,'雲仙岳' if block=='47818' else '阿蘇山')
            info['status']=status
            if status=='no_hourly_table':
                plain=cell(re.sub(r'<(script|style)\b.*?</\1>', '',text,flags=re.S|re.I))
                info['message']=next((' '.join(line.split())[:160] for line in plain.splitlines()
                                     if any(k in line for k in ('年月日','観測データが','選択された日','表示でき'))), '')
        except requests.RequestException:
            info['status']='request_error'
        attempts.append(info)
        if rows: break
    return rows,dict(station=block,date=str(day),status=attempts[-1]['status'],attempts=attempts,
                     valid_hours=len(rows),fog_hours=sum(v<1 and w=='霧' for v,w in rows.values()))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('archive_dir',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    rows,archives=read_archives(a.archive_dir)
    if not archives or not rows: raise SystemExit('No camera archive or timestamped camera rows')
    a.out.mkdir(parents=True,exist_ok=True)
    pairs=[p for x,y in PAIRS for p in pair_frames(rows,x,y)]
    obs={503:{},504:{}}
    sources=[]
    for group,station in STATIONS.items():
        days={shot(r).date() for r in rows if r['vc']//100==group}
        for day in sorted(days):
            o,src=fetch_obs(day,station)
            sources.append(src)
            obs[group].update(o)
    checks=[]
    for control_day in (date(2025,10,1),date(2026,12,20)):
        _, check=fetch_obs(control_day, STATIONS[504])
        checks.append(check)
    # WMO 47818: 32°44.2′,130°15.7′,678 m; Nodake: 32°44.54′,130°17.26′,1120 m.
    geo={50401:(round(1.852*math.hypot(.34,1.56*math.cos(math.radians(32.74))),3),442)}
    # The relocated 50402 viewpoint and current visibility match for Aso are not established.
    for r in rows:
        group=r['vc']//100
        hit=closest(shot(r),obs.get(group,{}))
        km,dz=geo.get(r['vc'],(None,None))
        r.update(station=STATIONS.get(group,(None,None))[1],station_distance_km=km,station_dz_m=dz,
                 obs_time=hit[0].isoformat() if hit else None,lag_min=hit[1] if hit else None,
                 station_visibility_km=hit[2][0] if hit else None,station_weather=hit[2][1] if hit else None,
                 camera_target=observed_target(km,dz,*hit[2]) if hit else None)
    report=dict(archives=archives,station_sources=sources,jma_control_checks=checks,frames=len(rows),
                image_frames=sum(r['jpeg'] for r in rows),
                station_time_matches=sum(r['obs_time'] is not None for r in rows),
                time_matches_with_jpeg=sum(r['obs_time'] is not None and r['jpeg'] for r in rows),
                camera_targets=sum(r['camera_target'] is not None for r in rows),
                camera_counts={str(vc):dict(frames=sum(r['vc']==vc and r['status']=='ok' for r in rows),
                                       jpegs=sum(r['vc']==vc and r['jpeg'] for r in rows),
                                       time_matches=sum(r['vc']==vc and r['obs_time'] is not None for r in rows)) for vc in CAMS},
                pair_counts={f'{x}-{y}':dict(frames=sum((r['camera_a'],r['camera_b'])==(x,y) for r in pairs),
                     both_jpeg=sum((r['camera_a'],r['camera_b'])==(x,y) and r['both_jpeg'] for r in pairs),
                     daylight_both_jpeg=sum((r['camera_a'],r['camera_b'])==(x,y) and r['both_jpeg'] and r['daylight'] for r in pairs))
                     for x,y in PAIRS})
    for name,table in [('camera_station_candidates',rows),('camera_pair_candidates',pairs)]:
        if table:
            with (a.out/(name+'.csv')).open('w',newline='',encoding='utf-8') as f:
                w=csv.DictWriter(f,fieldnames=list(table[0]))
                w.writeheader()
                w.writerows(table)
    data=json.dumps(report,indent=2,ensure_ascii=False)
    (a.out/'support.json').write_text(data)
    print(data)

if __name__=='__main__':
    main()
