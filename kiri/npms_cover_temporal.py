"""Repeated observed cover; no non-detections inferred from species lists."""
import numpy as np
import pandas as pd
YEARS=(2021,2022,2023,2024)

def visits(samples,attributes):
    """Choose one visit per year/season using only survey metadata.
    Same plot, habitat, monad and station; fixed date target and <=30-day span.
    """
    a=attributes.loc[attributes.caption.eq("NPMS Habitat"),["sample_id","text_value"]].dropna().drop_duplicates()
    a=a[~a.sample_id.duplicated(keep=False)].rename(columns={"sample_id":"id","text_value":"habitat"})
    q=samples[samples.survey_id.eq("154")].merge(a,on="id",validate="one_to_one")
    q=q[q.habitat.ne("Not in scheme")&q.habitat.ne("")].copy()
    dates=pd.to_datetime(q.date_start,errors="coerce",dayfirst=True,format="mixed")
    q["year"]=dates.dt.year
    q["month"]=dates.dt.month
    q=q[q.year.isin(YEARS)&q.month.between(4,9)].copy()
    q["year"]=q.year.astype(int)
    dates=dates.loc[q.index]
    q["season"]=np.where(q.month.le(6),"spring","late_summer")
    q["calendar_day"]=pd.to_datetime("2001-"+dates.dt.strftime("%m-%d")).dt.dayofyear
    q["target_day"]=np.where(q.season.eq("spring"),152,227)
    q["date_gap"]=(q.calendar_day-q.target_day).abs()
    group=["location_id","station","monad","habitat","season"]
    q=q.dropna(subset=group)
    q=q.sort_values(["date_gap","calendar_day","id"]).drop_duplicates(group+["year"])
    chosen=[]
    for _,g in q.groupby(group,sort=True):
        if set(g.year)!=set(YEARS) or g.calendar_day.max()-g.calendar_day.min()>30:continue
        t=g.copy()
        t["same_recorder_account"]=bool(t.created_by_id.notna().all() and t.created_by_id.nunique()==1)
        chosen.append(t)
    if not chosen:return q.iloc[:0].assign(same_recorder_account=pd.Series(dtype=bool),site=pd.Series(dtype=str))
    out=pd.concat(chosen,ignore_index=True)
    # One plot-season must have exactly one matching habitat/monad/station
    # series. Discard all ambiguous series, never choose by species counts.
    counts=out.groupby(["location_id","season"]).size()
    good=counts[counts.eq(4)].reset_index()[["location_id","season"]]
    out=out.merge(good,on=["location_id","season"],validate="many_to_one")
    out["site"]=out.location_id.astype(str)
    if out.duplicated(["site","season","year"]).any():raise ValueError("duplicate selected visit")
    return out

def clean_occurrences(o):
    if len(o)!=271701:raise ValueError("pinned occurrence count")
    q=o[o.id.notna()].drop_duplicates().copy()
    q=q[~q.id.duplicated(keep=False)].copy()
    if len(q)!=265979:raise ValueError("V0.17 occurrence key replay")
    return q

def cover_wide(v,occ,domin,verified_only=True):
    """Use explicit finite midpoints for observed species in all four visits.
    Conflicting repeated sample-taxon records are excluded. Missing cover,
    unlisted species and non-verified status are never set to zero.
    """
    lookup=domin[["domin","midPoint"]].dropna(subset=["domin"]).copy()
    lookup["value"]=pd.to_numeric(lookup.midPoint,errors="coerce")
    lookup=lookup[["domin","value"]].drop_duplicates()
    lookup=lookup[~lookup.domin.duplicated(keep=False)&lookup.value.between(0,100)].copy()
    q=occ[occ.sample_id.isin(v.id)&occ.taxonversionkey.notna()].copy()
    q=q[q.record_status.eq("V") if verified_only else q.record_status.isin(["V","C"])]
    q=q.rename(columns={"taxonversionkey":"sp"})
    q=q.merge(lookup,on="domin",how="left",validate="many_to_one")
    # Reject all ambiguous multiple entries even when only one has cover.
    q=q[~q.duplicated(["sample_id","sp"],keep=False)&q.value.notna()].copy()
    q=q.merge(v[["id","site","year"]].rename(columns={"id":"sample_id"}),on="sample_id",validate="many_to_one")
    if q.duplicated(["site","sp","year"]).any():raise ValueError("multiple selected cover records")
    if not len(q):return pd.DataFrame(columns=["site","sp",*YEARS]),len(lookup),0
    wide=q.pivot(index=["site","sp"],columns="year",values="value").reindex(columns=YEARS).dropna().reset_index()
    return wide,len(lookup),len(q)
