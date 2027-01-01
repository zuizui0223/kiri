"""RF60: independent-in-time endpoint audit of frozen RF57, no refitting.
Six RF55 NOAA stations; 1991–2020 comparison with release climatology and
2026 unseen evaluation year (if archive is available). 2025 code audit only.
Explicit present weather reports vs visibility-only and saturated low visibility.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import io,json,time
import requests,numpy as np,pandas as pd
O=Path('rf60');O.mkdir(exist_ok=True)
Q={'0','1','4','5'}
C=pd.read_csv('rf55/catalog.csv')
C=C[C.source.eq('NOAA_2025')&C.raster_valid&C.height_ok&C.observed_groups.gt(0)]
assert len(C)==6
P=pd.read_csv('rf57/external_frozen_months.csv')
# All monthly predictions predate this run.
assert len(P[P.site.isin(C.site)])==72
def fetch(url):
    for i in range(3):
        try:
            r=requests.get(url,timeout=40,headers={'User-Agent':'Kiri reproducible research github.com/zuizui0223/kiri'})
            if r.status_code in (400,401,403,404):return r
            if r.status_code==429 or r.status_code>=500:time.sleep(2**i);continue
            return r
        except (requests.Timeout,requests.ConnectionError):
            if i==2:raise
            time.sleep(2**i)
    return r
def measure(A,c):
    if c not in A:return pd.Series(np.nan,index=A.index)
    f=A[c].str.split(',',expand=True)
    if f.shape[1]<2:return pd.Series(np.nan,index=A.index)
    return pd.to_numeric(f[0],errors='coerce').where(f[1].isin(Q))
def wx(A):
    valid=np.zeros(len(A),bool);fog=np.zeros(len(A),bool)
    for c in [f'MW{i}' for i in range(1,8)]+[f'AW{i}' for i in range(1,5)]:
        if c not in A:continue
        v=measure(A,c)
        ok=v.between(0,99).to_numpy()
        # 40 manual = fog at a distance, 28 manual/20 automated = previous hour;
        # excluded. Shallow fog codes 11/12 excluded in main visibility endpoint.
        hit=(v.between(41,49) if c.startswith('MW') else v.between(30,35)).to_numpy()
        valid|=ok;fog|=hit
    return valid,fog
def one(z):
    r,year=z;sid=str(r.site).removeprefix('NOAA_')
    url=f'https://noaa-global-hourly-pds.s3.amazonaws.com/{year}/{sid}.csv'
    audit=dict(site=r.site,year=year,url=url)
    try:
        u=fetch(url);audit['status']=u.status_code
        if u.status_code!=200:return [],audit
        A=pd.read_csv(io.StringIO(u.text),dtype=str,low_memory=False)
        if len(A)==0 or not set(['DATE','LATITUDE','LONGITUDE','ELEVATION','VIS']).issubset(A):return [],dict(audit,reason='required field absent')
        lat=pd.to_numeric(A.LATITUDE,errors='coerce');lon=pd.to_numeric(A.LONGITUDE,errors='coerce');h=pd.to_numeric(A.ELEVATION,errors='coerce')
        # Prevent old station relocations from silently changing the point.
        A=A[(abs(lat-r.lat)<=.03)&(abs(lon-r.lon)<=.03)&(abs(h-r.elev)<=100)].copy()
        if A.empty:return [],dict(audit,reason='station location mismatch')
        vis=measure(A,'VIS');vis=vis.where(vis.between(0,999998))
        temp=measure(A,'TMP');dew=measure(A,'DEW')
        temp=temp.where(temp.between(-800,600));dew=dew.where(dew.between(-800,600))
        saturation=(temp-dew).between(-5,10);tdvalid=(temp-dew).between(-5,800)
        validwx,fogwx=wx(A)
        dt=pd.to_datetime(A.DATE,errors='coerce',utc=True).dt.tz_convert('Asia/Tokyo')
        ht=dt.dt.round('h');dif=(dt-ht).abs().dt.total_seconds()
        B=pd.DataFrame(dict(t=ht,dif=dif,vis=vis,fogwx=fogwx,wxvalid=validwx,sat=saturation,tdvalid=tdvalid)).dropna(subset=['t','vis'])
        B=B.sort_values(['t','dif']).drop_duplicates('t')
        B=B[B.t.dt.year.eq(year)&B.t.dt.hour.isin(range(0,24,3))].copy()
        B['month']=B.t.dt.month;B['hour']=B.t.dt.hour;B['lowvis']=B.vis<1000
        B['explicit_fog_lowvis']=B.lowvis&B.fogwx
        B['near_saturated_lowvis']=B.lowvis&B.sat
        audit.update(valid_3h=len(B),wx_valid=int(B.wxvalid.sum()),td_valid=int(B.tdvalid.sum()),wx_fog=int(B.fogwx.sum()),lowvis=int(B.lowvis.sum()))
        G=B.groupby(['month','hour']).size().rename('base_n')
        out=[]
        for a,ok in [('lowvis',np.ones(len(B),bool)),('explicit_fog_lowvis',B.wxvalid),('near_saturated_lowvis',B.tdvalid)]:
            S=B[ok].groupby(['month','hour']).agg(n=(a,'size'),observed=(a,'mean')).join(G).reset_index()
            for m,F in S.groupby('month'):
                if len(F)!=8 or F.n.min()<10:continue
                if (F.n/F.base_n).min()<.80:continue
                out.append(dict(site=r.site,year=int(year),month=int(m),endpoint=a,observed=float(F.observed.mean()),n=int(F.n.sum()),min_hour_coverage=float((F.n/F.base_n).min())))
        return out,dict(audit,eligible_rows=len(out))
    except Exception as e:return [],dict(audit,error=str(e)[:300])
tasks=[(r,y) for r in C.itertuples(index=False) for y in list(range(1991,2021))+[2025,2026]]
rows=[];audit=[]
with ThreadPoolExecutor(8) as ex:
    for data,z in ex.map(one,tasks):rows.extend(data);audit.append(z)
    # No selection on outcome.
R=pd.DataFrame(rows,columns=['site','year','month','endpoint','observed','n','min_hour_coverage'])
R.to_csv(O/'year_month_observations.csv',index=False)
pd.DataFrame(audit).to_csv(O/'acquisition_audit.csv',index=False)
assert len(R)>0,'No eligible observational months'
# Site normal based on equal-weight years for each calendar month. Keep a
# minimum of 15 accepted years of the 30-year normal; 6 covered months per site.
N=R[R.year.between(1991,2020)].groupby(['site','month','endpoint']).agg(observed=('observed','mean'),years=('year','nunique'),n=('n','sum')).reset_index()
N=N[N.years.ge(15)].assign(panel='1991_2020_normals')
T=R[R.year.isin([2025,2026])].assign(years=1,panel=lambda q:q.year.astype(str)+'_annual')
U=pd.concat([N,T[N.columns]],ignore_index=True)
U=U[U.groupby(['panel','site','endpoint']).month.transform('size').ge(6)]
U=U.merge(P,on=['site','month'],validate='m:1').merge(C[['site','name']],on='site',validate='m:1')
U.to_csv(O/'observed_vs_frozen.csv',index=False)
S=[]
for a in ['v12','rf54','relative_cap']:
    z=U.assign(arm=a,ae=abs(U[a]-U.observed),se=(U[a]-U.observed)**2,bias=U[a]-U.observed)
    S.append(z.groupby(['panel','endpoint','site','name','arm']).agg(mae=('ae','mean'),mse=('se','mean'),bias=('bias','mean'),months=('month','size'),observed_hours=('n','sum'),min_years=('years','min')).reset_index())
S=pd.concat(S,ignore_index=True);S.to_csv(O/'site_scores.csv',index=False)
M=S.groupby(['panel','endpoint','arm']).agg(mae=('mae','mean'),mse=('mse','mean'),bias=('bias','mean'),sites=('site','nunique'),months=('months','sum'),observed_hours=('observed_hours','sum'),min_years=('min_years','min')).reset_index();M.to_csv(O/'macro_scores.csv',index=False)
J=dict(product_modified=False,method='fixed RF57, no refit; six previously evaluated locations, 2026 held year if available, 1991–2020 period-matched endpoint comparison',files_attempted=len(tasks),files_http200=sum(x.get('status')==200 for x in audit),year_month_endpoint_rows=len(R),scores=M.to_dict('records'),limits='NOAA Global Hourly; require quality visibility, station coordinates/elevation consistent, 8 three-hour clocks, >=10 days each, >=80% paired weather/thermo availability. Zero fog codes only when valid weather codes present; low visibility alone and near-saturated low visibility not uniquely fog. Existing Kiri may have used historical observations, not a new site validation. Missing 2026 files remain missing.')
(O/'decision.json').write_text(json.dumps(J,indent=2));print(json.dumps(J,indent=2))
