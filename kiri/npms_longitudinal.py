"""Inventory visits and mapped observed cover, 2015–24.

Visit selection independent of species; both endpoints actually recorded.
Unlisted species and missing cover never become zero.
"""
import numpy as np
import pandas as pd
from kiri.fog_longitudinal import YEARS,consecutive

GROUP=["location_id","station","monad","habitat","season"]

def annual_visits(samples,attributes):
    a=attributes.loc[attributes.caption.eq("NPMS Habitat"),["sample_id","text_value"]].dropna().drop_duplicates()
    a=a[~a.sample_id.duplicated(keep=False)].rename(columns={"sample_id":"id","text_value":"habitat"})
    q=samples[samples.survey_id.eq("154")].merge(a,on="id",validate="one_to_one")
    q=q[q.habitat.ne("Not in scheme")&q.habitat.ne("")].copy()
    dates=pd.to_datetime(q.date_start,errors="coerce",dayfirst=True,format="mixed")
    q["year"]=dates.dt.year
    q["month"]=dates.dt.month
    q=q[q.year.isin(YEARS)&q.month.between(4,9)].copy()
    q["year"]=q.year.astype(int)
    q["season"]=np.where(q.month.le(6),"spring","late_summer")
    q["calendar_day"]=pd.to_datetime("2001-"+dates.loc[q.index].dt.strftime("%m-%d")).dt.dayofyear
    q["date_gap"]=(q.calendar_day-np.where(q.season.eq("spring"),152,227)).abs()
    q=q.dropna(subset=GROUP).sort_values(["date_gap","calendar_day","id"]).drop_duplicates(GROUP+["year"])
    # Ambiguous habitat/monad/station assignment for a location-season-year
    # is quarantined, never resolved with species information.
    q=q[~q.duplicated(["location_id","season","year"],keep=False)].copy()
    q["site"]=q.location_id.astype(str)
    return q

def visit_pairs(v):
    k=["site","station","monad","habitat","season"]
    q=v[k+["id","year","calendar_day","created_by_id"]].copy()
    old=q.rename(columns={"id":"prior_id","calendar_day":"prior_day","created_by_id":"prior_account"})
    old["year"]+=1
    a=q.merge(old,on=k+["year"],validate="one_to_one")
    a=a[a.year.ne(2021)&a.calendar_day.sub(a.prior_day).abs().le(30)].copy()
    a["same_account"]=a.created_by_id.notna()&a.prior_account.notna()&a.created_by_id.eq(a.prior_account)
    return a

def cover_differences(pairs,occ,domin,verified_only):
    ids=set(pairs.id)|set(pairs.prior_id)
    lookup=domin[["domin","midPoint"]].dropna(subset=["domin"]).copy()
    lookup["value"]=pd.to_numeric(lookup.midPoint,errors="coerce")
    lookup=lookup[["domin","value"]].drop_duplicates()
    lookup=lookup[~lookup.domin.duplicated(keep=False)&lookup.value.between(0,100)]
    q=occ[occ.sample_id.isin(ids)&occ.taxonversionkey.notna()].rename(columns={"taxonversionkey":"sp"}).copy()
    q=q[~q.duplicated(["sample_id","sp"],keep=False)]
    q=q[q.record_status.eq("V") if verified_only else q.record_status.isin(["V","C"])]
    q=q.merge(lookup,on="domin",how="inner",validate="many_to_one")[["sample_id","sp","value"]]
    a=pairs[["site","station","season","year","id","prior_id"]].merge(q,left_on="id",right_on="sample_id")
    b=q.rename(columns={"sample_id":"prior_id","value":"prior"})
    a=a.merge(b,on=["prior_id","sp"],validate="many_to_one")
    a["delta"]=np.log1p(a.value)-np.log1p(a.prior)
    return a[["site","station","season","year","sp","delta"]],len(lookup)
