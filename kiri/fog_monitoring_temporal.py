"""Within-site annual index changes, not occupancy or causal fog effects."""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
YEARS=[2021,2022,2023,2024]
X=["dt","dr","df"]
MIN_STATIONS=12
MIN_BLOCKS=6

def common_daily_weather(tables):
    """Same month/day in all four years; leap day omitted. Only complete
    24-hour precipitation reports D/F/G accepted; missing is not dry."""
    ds=[]
    for year in YEARS:
        d=tables[year].copy()
        if d.DATE.duplicated().any():raise ValueError("duplicate daily date")
        dt=pd.to_datetime(d.DATE,errors="coerce")
        if dt.isna().any() or not dt.dt.year.eq(year).all():raise ValueError("invalid daily dates")
        d["md"]=dt.dt.strftime("%m-%d")
        t=pd.to_numeric(d.TEMP,errors="coerce")
        p=pd.to_numeric(d.PRCP,errors="coerce")
        n=pd.to_numeric(d.TEMP_ATTRIBUTES,errors="coerce")
        good=t.between(-130,150)&n.ge(4)&p.ge(0)&p.lt(99.99)&d.PRCP_ATTRIBUTES.str.strip().isin(["D","F","G"])
        d=d[good&d.md.ne("02-29")].copy()
        ds.append(pd.DataFrame({"md":d.md,"t"+str(year):(t.loc[d.index]-32)*5/9,"r"+str(year):p.loc[d.index]*25.4}))
    w=ds[0]
    for d in ds[1:]:w=w.merge(d,on="md",validate="one_to_one")
    dates=pd.date_range("2021-01-01","2021-12-31")
    denom=pd.Series(dates.month).value_counts().sort_index()
    month=w.md.str[:2].astype(int).value_counts().reindex(range(1,13),fill_value=0)
    coverage=len(w)/365
    minimum=float((month/denom).min())
    info=dict(common_days=len(w),coverage=coverage,min_month_coverage=minimum)
    if coverage<.90 or minimum<.80:return info,None
    return info,{year:dict(temperature=float(w["t"+str(year)].mean()),rain_daily=float(w["r"+str(year)].mean())) for year in YEARS}

def change_table(wide,sites,weather,min_sites):
    """Same four-year index entries for a species at each site; equal site
    weights within a station. No missing annual value recoded to zero."""
    a=wide.merge(sites[["site","station"]],on="site",validate="many_to_one")
    if a.duplicated(["site","sp"]).any():raise ValueError("duplicate site-species")
    for year in YEARS:a[year]=np.log1p(a[year])
    a["early"]=a[2022]-a[2021];a["late"]=a[2024]-a[2023]
    s=a.groupby(["sp","station"]).agg(early=("early","mean"),late=("late","mean"),n_sites=("site","nunique")).reset_index()
    s=s[s.n_sites.ge(min_sites)]
    return s.merge(weather,on="station",validate="many_to_one")

def fit(d,cols):
    sc=StandardScaler().fit(d[cols])
    if (sc.var_<=1e-14).any():raise ValueError("constant predictor")
    x=sc.transform(d[cols]);m=Ridge(alpha=1.).fit(x,d.y)
    return sc,m

def residual_fraction(d):
    x=StandardScaler().fit_transform(d[X])
    if np.std(x[:,-1])<1e-12:return 0.
    q=np.column_stack([np.ones(len(x)),x[:,:2]])
    return float(np.std(x[:,-1]-q@np.linalg.lstsq(q,x[:,-1],rcond=None)[0]))

def screen(g):
    r=dict(sp=str(g.sp.iloc[0]),stations=len(g),blocks=int(g.block.nunique()),status="blocked",reason="")
    if len(g)<MIN_STATIONS or g.block.nunique()<MIN_BLOCKS:return dict(r,reason="insufficient_station_blocks")
    a=g[["station","block","early","dt_early","dr_early","df_early"]].rename(columns={"early":"y",**{v+"_early":v for v in X}})
    b=g[["station","block","late","dt_late","dr_late","df_late"]].rename(columns={"late":"y",**{v+"_late":v for v in X}})
    b=b[((b[X]>=a[X].min())&(b[X]<=a[X].max())).all(axis=1)].copy()
    r.update(validation_stations=len(b),validation_blocks=int(b.block.nunique()),overlap=len(b)/len(a))
    if len(b)<MIN_STATIONS or b.block.nunique()<MIN_BLOCKS or len(b)/len(a)<.70:return dict(r,reason="insufficient_temporal_overlap")
    if min(residual_fraction(a),residual_fraction(b))<.2:return dict(r,reason="fog_not_separable")
    if min(float(a.y.std()),float(b.y.std()))<1e-8:return dict(r,reason="constant_index_change")
    try:
        sc0,m0=fit(a,X[:2]);sc1,m1=fit(a,X);sc2,m2=fit(b,X)
    except ValueError:return dict(r,reason="constant_predictor")
    p0=m0.predict(sc0.transform(b[X[:2]]));p1=m1.predict(sc1.transform(b[X]))
    # Temporal pattern, not absolute forecasting: remove each period's
    # overall mean index change, including the observed evaluation mean.
    y=b.y.to_numpy();y=y-y.mean()
    p0-=p0.mean();p1-=p1.mean()
    d=b.assign(delta=(y-p0)**2-(y-p1)**2).groupby("block").delta.mean()
    beta0=float(m1.coef_[-1]);beta1=float(m2.coef_[-1])
    direction=1 if min(beta0,beta1)>=.02 else -1 if max(beta0,beta1)<=-.02 else 0
    r.update(status="tested",reason="",beta_early=beta0,beta_late_refit=beta1,direction=direction,
        delta_centered_mse=float(d.mean()),median_delta_centered_mse=float(d.median()),
        blocks_improved=int((d>0).sum()),blocks_tested=len(d),
        temporal_fog_index_signal=bool(direction and d.mean()>0 and d.median()>0 and (d>0).sum()>len(d)/2))
    return r
