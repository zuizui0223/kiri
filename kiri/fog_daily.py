"""Short-term observed fog and relative recording composition.
Matched dates fix station and calendar month/year, not activity vs detection.
"""
import numpy as np
import pandas as pd

QC={"0","1","4","5"}
def decode_weather(name,value):
    p=str(value).split(",")
    try:
        if name in ("TMP","DEW"):
            if len(p)<2 or p[1] not in QC:return np.nan
            a=int(p[0])/10.
            return a if -90<=a<=65 else np.nan
        if name=="WND":
            if len(p)<5 or p[4] not in QC:return np.nan
            a=int(p[3])/10.
            return a if 0<=a<=80 else np.nan
    except (ValueError,TypeError):return np.nan
    return np.nan

def daily(d,year):
    """JST 09 and 15 observations (00/06 UTC); both slots labelled.
    Positive = >=1 current fog label, negative = both >=5km visibility.
    Unknown or intermediate conditions are not clear.
    """
    q=d.copy()
    t=pd.to_datetime(q.slot,utc=True)
    q=q[t.dt.hour.isin([0,6])].copy()
    t=pd.to_datetime(q.slot,utc=True).dt.tz_convert("Asia/Tokyo")
    q["day"]=t.dt.strftime("%Y-%m-%d");q["hour"]=t.dt.hour
    if q.duplicated(["day","hour"]).any():raise ValueError("duplicate scheduled hour")
    rows=[]
    for day,g in q.groupby("day",sort=True):
        if not day.startswith(str(year)) or len(g)!=2 or set(g.hour)!={9,15}:continue
        if g.fog.isna().any():continue
        if g.fog.eq(1).any():label=1
        elif g.fog.eq(0).all() and g.visibility_m.ge(5000).all():label=0
        else:continue
        vals=g[["temperature_C","wind_ms"]].to_numpy(float)
        if not np.isfinite(vals).all():continue
        dd=(g.temperature_C-g.dewpoint_C).to_numpy(float)
        depress=float(np.mean(dd)) if np.isfinite(dd).all() and np.min(dd)>=-1 else np.nan
        rows.append(dict(day=day,fog=label,temperature=float(vals[:,0].mean()),wind=float(vals[:,1].mean()),
            depression=depress,explicit_negative=bool(label==0 and g.weather_code_available.all())))
    return pd.DataFrame(rows,columns=["day","fog","temperature","wind","depression","explicit_negative"])

def match_days(days,moisture=False):
    """No species information in the deterministic greedy matching.
    Days must have target-group records. No day reuse within each analysis.
    Match within station x year-month x weekday/weekend, <=14 days,
    <=3 C temperature and <=2 m/s wind. Optional <=2 C depression.
    """
    if days.duplicated(["station","day"]).any():raise ValueError("duplicate station day")
    q=days.copy();t=pd.to_datetime(q.day,errors="raise")
    q["month"]=t.dt.strftime("%Y-%m");q["weekend"]=t.dt.dayofweek.ge(5)
    q["ordinal"]=(t-pd.Timestamp("1970-01-01")).dt.days
    rows=[]
    for (site,month,weekend),g in q.groupby(["station","month","weekend"],sort=True):
        a=g[g.fog.eq(1)];b=g[g.fog.eq(0)]
        options=[]
        for x in a.itertuples():
            for y in b.itertuples():
                dt=abs(x.ordinal-y.ordinal);temp=abs(x.temperature-y.temperature);wind=abs(x.wind-y.wind)
                if dt>14 or temp>3 or wind>2:continue
                dd=abs(x.depression-y.depression)
                if moisture and (not np.isfinite(dd) or dd>2):continue
                cost=dt/14+temp/3+wind/2+(dd/2 if moisture else 0)
                options.append((cost,x.day,y.day,dt,temp,wind,dd))
        used=set()
        for cost,x,y,dt,temp,wind,dd in sorted(options):
            if x in used or y in used:continue
            used.update([x,y]);rows.append(dict(station=site,month=month,fog_day=x,clear_day=y,
                day_gap=int(dt),temperature_gap=float(temp),wind_gap=float(wind),
                depression_gap=float(dd) if np.isfinite(dd) else np.nan))
    return pd.DataFrame(rows,columns=["station","month","fog_day","clear_day","day_gap","temperature_gap","wind_gap","depression_gap"])

def aggregate_contrast(counts,pairs,sites,classes):
    """Relative share change per pair; equal pair weight within site,
    equal site weight within region. Unmodeled species pooled as other.
    """
    q=counts.copy()
    q["label"]=q.sp.where(q.sp.isin(classes),"__other__")
    mat=q.groupby(["station","day","label"]).n.sum().unstack(fill_value=0)
    cols=list(classes)+["__other__"]
    mat=mat.reindex(columns=cols,fill_value=0)
    k0=pd.MultiIndex.from_frame(pairs[["station","fog_day"]].rename(columns={"fog_day":"day"}))
    k1=pd.MultiIndex.from_frame(pairs[["station","clear_day"]].rename(columns={"clear_day":"day"}))
    a=mat.reindex(k0).to_numpy(float);b=mat.reindex(k1).to_numpy(float)
    if not np.isfinite(a).all() or not np.isfinite(b).all() or (a.sum(axis=1)<=0).any() or (b.sum(axis=1)<=0).any():
        raise ValueError("matched day without records")
    delta=a/a.sum(axis=1)[:,None]-b/b.sum(axis=1)[:,None]
    f=pd.DataFrame(delta,columns=cols);f["station"]=pairs.station.to_numpy()
    s=f.groupby("station")[cols].mean().reset_index().merge(sites[["station","region","split"]],on="station",validate="one_to_one")
    r=s.groupby(["split","region"])[cols].mean()
    return s,r

def evaluate(counts,weather,sites,candidates=None,moisture=False):
    """Community projection estimated in discovery regions, assessed in held-out
    regions. Candidate-specific share differences are descriptive only.
    """
    r=dict(status="blocked",reason="",moisture_matched=moisture)
    if counts.duplicated(["station","day","sp"]).any():raise ValueError("duplicate count")
    n=counts.n.to_numpy(float)
    if not np.isfinite(n).all() or (n<=0).any() or (n!=np.floor(n)).any():raise ValueError("invalid count")
    if sites.station.duplicated().any() or sites.groupby("region").split.nunique().max()>1:
        raise ValueError("invalid spatial split")
    dates=counts[["station","day"]].drop_duplicates()
    day=weather.merge(dates,on=["station","day"],validate="one_to_one")
    r.update(joined_days=len(day),fog_days=int(day.fog.eq(1).sum()),clear_days=int(day.fog.eq(0).sum()))
    pairs=match_days(day,moisture)
    if pairs.empty:return dict(r,reason="no_matched_pairs",matched_pairs=0),[]
    p=pairs.merge(sites[["station","region","split"]],on="station",validate="many_to_one")
    tr=p[p.split.eq("discovery")];te=p[p.split.eq("validation")]
    r.update(matched_pairs=len(p),train_pairs=len(tr),test_pairs=len(te),
        train_sites=tr.station.nunique(),test_sites=te.station.nunique(),
        train_regions=tr.region.nunique(),test_regions=te.region.nunique(),
        mean_temp_gap=float(p.temperature_gap.mean()),mean_wind_gap=float(p.wind_gap.mean()),
        median_day_gap=float(p.day_gap.median()))
    if min(len(tr),len(te))<30 or min(tr.station.nunique(),te.station.nunique())<8 or min(tr.region.nunique(),te.region.nunique())<4:
        return dict(r,reason="insufficient_matched_spatial_support"),[]
    # Discovery species eligibility only from the actual matched dates.
    def matched_counts(q):
        keys=pd.concat([q[["station","fog_day"]].rename(columns={"fog_day":"day"}),
                        q[["station","clear_day"]].rename(columns={"clear_day":"day"})]).drop_duplicates()
        return counts.merge(keys,on=["station","day"],validate="many_to_one")
    a=matched_counts(tr);b=matched_counts(te)
    f=a.groupby("sp").agg(n=("n","sum"),sites=("station","nunique"))
    classes=sorted(f.index[(f.n>=10)&(f.sites>=3)])
    if len(classes)<3 or "__other__" in classes or a.loc[~a.sp.isin(classes),"n"].sum()<=0:
        return dict(r,reason="insufficient_training_species"),[]
    s,v=aggregate_contrast(pd.concat([a,b]),p,sites,classes)
    x=v.loc["discovery"].mean(axis=0).to_numpy(float)
    norm=float(np.linalg.norm(x))
    if norm<=1e-12:return dict(r,reason="zero_discovery_contrast"),[]
    test=v.loc["validation"];proj=test.to_numpy()@(x/norm)
    yy=test.mean(axis=0).to_numpy(float)
    denom=float(np.linalg.norm(yy))
    cosine=float(x@yy/(norm*denom)) if denom>0 else None
    r.update(status="tested",reason="",modeled_species=len(classes),
        discovery_contrast_norm=norm,validation_mean_projection=float(proj.mean()),
        validation_median_projection=float(np.median(proj)),positive_regions=int((proj>0).sum()),
        validation_regions=len(proj),cosine=cosine,
        positive_community_projection=bool(proj.mean()>0 and np.median(proj)>0 and (proj>0).sum()>len(proj)/2))
    # Frozen candidate contrasts can be examined even if the pooled projection
    # fails, but not promoted to confirmed species. Keep all blocked rows.
    rr=[]
    if candidates is not None:
        bfreq=b.groupby("sp").station.nunique()
        for c in candidates.itertuples(index=False):
            sp=str(c.sp);rec=dict(sp=sp,species_name=c.species_name,original_direction=int(c.original_direction),status="blocked")
            if sp not in classes or int(bfreq.get(sp,0))<3:
                rr.append(dict(rec,reason="insufficient_matched_species_support"));continue
            i=classes.index(sp);a0=float(x[i]);a1=float(yy[i])
            rr.append(dict(rec,status="tested",reason="",discovery_share_difference=a0,validation_share_difference=a1,
                acute_sign_matches_chronic=bool(np.sign(a0)==c.original_direction and np.sign(a1)==c.original_direction)))
    return r,rr
