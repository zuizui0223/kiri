#!/usr/bin/env python
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import re,unicodedata,calendar,fitz,requests,json,hashlib
import pandas as pd,numpy as np
O=Path('rf68b');O.mkdir(exist_ok=True)
H=pd.read_csv('rf68/frozen_9jst.csv')
C=pd.read_csv('rf68/frozen_sites.csv');c=C.iloc[0]
ARMS=[a for a in H if a not in ['site','season','clock_jst']]
H.to_csv(O/'frozen_9jst.csv',index=False)
def norm(s):return re.sub(r'\s+','',unicodedata.normalize('NFKC',s)).replace('．','.')
def cx(w):return (w[0]+w[2])/2
def cy(w):return (w[1]+w[3])/2
def parse_page(pg,year,month):
    # Locate actual header character rectangles including adjacent CJK words
    # merged by PDF text extraction. Read dates/weather at glyph level.
    def centers(term):
        return [(float(q.x0),float(q.y0),float(q.x1),float(q.y1),term) for q in pg.search_for(term)]
    pairs=[(a,b) for a in centers('天気') for b in centers('雲量') if abs(cy(a)-cy(b))<4 and cx(a)>cx(b) and cy(a)<pg.rect.height*.35]
    if len(pairs)!=1:return [],'header weather/cloud not unique',dict(pairs=len(pairs))
    h,cloud=pairs[0];yh=cy(h)
    def col(term):return [q for q in centers(term) if abs(cy(q)-yh)<4]
    monthheads=sorted([q for q in col('月') if cx(q)<cx(cloud)],key=cx)
    dayheads=sorted([q for q in col('日') if cx(q)<cx(cloud)],key=cx)
    if not monthheads or not dayheads:return [],'month/day header missing',dict(monthheads=len(monthheads),dayheads=len(dayheads))
    mh,dh=monthheads[0],dayheads[0];mx,dx=cx(mh),cx(dh);gap=dx-mx
    if not gap>3:return [],'bad date geometry',dict(gap=gap)
    after=sorted([q for term in ['霧','霧氷','ｐＨ','pH','雨量','降水量','積雪'] for q in col(term) if cx(q)>cx(h)],key=cx)
    if not after:return [],'right weather header missing',None
    edges=[]
    for path in pg.get_drawings():
        for item in path['items']:
            if item[0]=='l':
                a,b=item[1:3]
                if abs(a.x-b.x)<.5 and abs(a.y-b.y)>pg.rect.height*.30 and min(a.y,b.y)<yh+10:edges.append(float((a.x+b.x)/2))
            elif item[0]=='re':
                q=item[1]
                if q.height>pg.rect.height*.30 and q.y0<yh+10:edges.extend([float(q.x0),float(q.x1)])
    edges=sorted(set(round(a,2) for a in edges))
    def bound(a,b):
        candidates=[e for e in edges if min(a,b)<e<max(a,b)]
        return min(candidates,key=lambda e:abs(e-(a+b)/2)) if candidates else (a+b)/2
    l=bound(cx(cloud),cx(h));r=bound(cx(h),cx(after[0]))
    date_mid=bound(mx,dx);date_l=mx-gap*.7;date_r=dx+gap*.7
    hi=col('最高')
    if hi:date_r=bound(dx,cx(hi[0]))
    chars=[]
    for b in pg.get_text('rawdict')['blocks']:
        for line in b.get('lines',[]):
            for span in line['spans']:
                for c in span.get('chars',[]):
                    if c['c'].strip():chars.append((*c['bbox'],c['c']))
    def cell(a,b,y):
        return norm(''.join(q[4] for q in sorted([q for q in chars if a<=cx(q)<b and abs(cy(q)-y)<3],key=cx)))
    candidates=sorted([q for q in chars if date_mid<=cx(q)<date_r and cy(q)>yh+2 and re.fullmatch(r'\d',norm(q[4]))],key=cy)
    nd=calendar.monthrange(year,month)[1];out=[]
    for q in candidates:
        yy=cy(q);dd=cell(date_mid,date_r,yy);mm=cell(date_l,date_mid,yy)
        if not re.fullmatch(r'\d{1,2}',dd) or mm!=str(month):continue
        d=int(dd)
        if not 1<=d<=nd or any(a['day']==d for a in out):continue
        weather=cell(l,r,yy)
        valid=bool(re.fullmatch(r'(?:快晴|晴れ?|曇り?|雨|雪|霧|みぞれ|霰|あられ|雹|ひょう|雷|霧雨|吹雪|にわか|砂|煙|薄曇|[0-9・/,+()\-])+',weather)) and bool(re.search('[晴曇雨雪霧雷霰雹れ]',weather))
        fog=bool(re.search('霧',weather.replace('霧雨',''))) if valid else None
        out.append(dict(year=year,month=month,day=d,weather=weather,valid=valid,fog=fog))
    info=dict(weather_left=l,weather_right=r,dates=len(out),expected=nd,month_x=mx,day_x=dx,date_l=date_l,date_r=date_r,grid_edges=len(edges))
    if len(out)!=nd:return out,'date rows not complete',info
    return out,'ok',info
def fetch_year(y):
    url=f'https://nature2.jp/marsh/weather/{y}.pdf'
    try:
        res=requests.get(url,timeout=30,headers={'User-Agent':'Kiri scientific station data audit (github.com/zuizui0223/kiri)'})
        z=dict(year=y,url=url,http=res.status_code,sha256=hashlib.sha256(res.content).hexdigest(),bytes=len(res.content))
        if res.status_code!=200 or not res.content.startswith(b'%PDF'):return [],[],dict(z,error='not PDF')
        doc=fitz.open(stream=res.content,filetype='pdf')
        z['pages']=len(doc)
        if len(doc)!=12:return [],[],dict(z,error='annual PDF pages !=12')
        text=''.join(norm(pg.get_text()) for pg in doc)
        # Exact coordinates 36°07′08.43″N 138°09′33.76″E observed in modern PDFs.
        # Earlier archive reports different/coarse coords; never silently assume location.
        def canonical(s):return re.sub(r'[\s°º′’\'″”":.,．。、]','',s)
        ct=canonical(text)
        exact=('北緯36070843東経138093376' in ct)
        address=('八島湿原' in text and '10618' in text)
        time9=('午前9時' in text or '午前9:00' in text)
        z.update(exact_geo=bool(exact),same_address=bool(address),time9=bool(time9),coordinate_excerpt=re.findall(r'北緯.{0,55}',text)[:1])
        rows=[];a=[]
        for m,pg in enumerate(doc,1):
            p,why,details=parse_page(pg,y,m)
            a.append(dict(year=y,month=m,status=why,weather_first5='|'.join(x['weather'] for x in p[:5]),**(details or {})))
            if why=='ok':
                for q in p:q.update(exact_geo=exact,same_address=address,time9=time9)
                rows.extend(p)
        return rows,a,z
    except Exception as ex:return [],[],dict(year=y,url=url,error=str(ex)[:300])
rows=[];audit=[];pageaudit=[]
# 30-year normal and contemporary sensitivity, finite public files only.
with ThreadPoolExecutor(3) as ex:
    for d,a,z in ex.map(fetch_year,range(1991,2026)):
        rows.extend(d);pageaudit.extend(a);audit.append(z)
        print('archive',z['year'],z.get('http'),len(d),z.get('exact_geo'),flush=True)
pd.DataFrame(audit).to_csv(O/'source_audit.csv',index=False)
pd.DataFrame(pageaudit).to_csv(O/'page_audit.csv',index=False)
D=pd.DataFrame(rows,columns=['year','month','day','weather','valid','fog','exact_geo','same_address','time9'])
# Share numerical labels, not whole source archive; weather codes frequency is audit.
D.groupby(['weather','valid'],dropna=False).size().rename('count').reset_index().to_csv(O/'weather_code_audit.csv',index=False)
D['season']=np.where(D.month.between(5,10),'warm','cold')
D['valid_fog']=D.valid&D.fog.eq(True)
# Exact metadata + 9am only primary; all matching address but uncertain geometry separate.
Y=[]
for panel,S in [('exact_1991_2020',D[D.exact_geo&D.time9&D.year.between(1991,2020)]),('same_address_1991_2020_sensitivity',D[D.same_address&D.time9&D.year.between(1991,2020)]),('exact_2021_2025_sensitivity',D[D.exact_geo&D.time9&D.year.between(2021,2025)])]:
    T=S.groupby(['year','season']).agg(n=('valid','sum'),n_fog=('valid_fog','sum'),rows=('valid','size')).reset_index()
    T['expected']=[sum(calendar.monthrange(int(q.year),m)[1] for m in (range(5,11) if q.season=='warm' else [1,2,3,4,11,12])) for q in T.itertuples()]
    T=T[T.n.ge(T.expected*.8)].copy();T['observed']=T.n_fog/T.n;T['panel']=panel
    Y.append(T)
Y=pd.concat(Y,ignore_index=True);Y.to_csv(O/'year_season_9jst.csv',index=False)
V=Y.groupby(['panel','season']).agg(observed=('observed','mean'),years=('year','nunique'),n=('n','sum'),n_fog=('n_fog','sum')).reset_index()
V=V[V.years.ge(np.where(V.panel.str.startswith('exact_2021'),2,5))]
M=V.merge(H,on='season',validate='m:1')
S=[]
for a in ARMS:
    q=M[['panel','season','observed','years','n','n_fog',a]].rename(columns={a:'prediction'}).copy();q['arm']=a;q['ae']=abs(q.prediction-q.observed);q['bias']=q.prediction-q.observed;S.append(q)
S=pd.concat(S,ignore_index=True);S.to_csv(O/'seasons_scored.csv',index=False)
Q=S.groupby(['panel','arm']).agg(mae=('ae','mean'),bias=('bias','mean'),seasons=('season','nunique'),observed_records=('n','sum')).reset_index()
Q.to_csv(O/'macro_scores.csv',index=False)
J=dict(product_modified=False,site=str(c.site),raster_valid=bool(c.raster_valid),height_ok=bool(c.height_ok),method=int(c.method),novel_region=bool(c.novel_region),camera_grid_km=float(c.camera_grid_km),original_atlas=bool(c.in_original),supported_fixed=bool(c.supported_fixed),supported_aug=bool(c.supported_aug),years_downloaded=sum(z.get('http')==200 for z in audit),days_parsed=len(D),valid_weather_days=int(D.valid.sum()),scores=json.loads(Q.to_json(orient='records')),limits='Only 9 JST weather column, separate whole-day fog marker excluded. Exact documented georeference primary, old same-address coarse coordinate separate sensitivity. May-Oct and Nov-Apr within each calendar year, 80% valid days, equal year weight, at least five normal-period years. Prediction is 1991-2020 seasonal 9 JST normal; not an all-hour or event forecast. Location novelty relative to RF55 and RF63 camera sets only. No RF63 tuning on observations.')
(O/'decision.json').write_text(json.dumps(J,indent=2));print(json.dumps(J,indent=2),flush=True)
