"""PoMS documented count reconciliation and fixed geometry capacity.

Exact identified-label capture counts, never occupancy or true abundance.
No model fitting. Flower row absence is not flower absence.
"""
import numpy as np
import pandas as pd
from scripts.uk_monitoring_fog import bng_corner
from scripts.uk_pair_capacity_ceiling import no_dem_geometry

FOCUS={"Apis mellifera":"bees","Myathropa florea":"hoverflies"}
FAMILIES={"Andrenidae","Apidae","Colletidae","Halictidae","Megachilidae","Melittidae","Syrphidae"}
CONTROL=("temperature_start","temperature_end","cloud_cover_start","cloud_cover_end","wind_speed_start","wind_speed_end",
         "exposure_sun","cast_shadow","vegetation_height_average","habitat_main","land_cover")

def nonneg(x):
    v=pd.to_numeric(x,errors="coerce")
    return v.where(np.isfinite(v)&v.ge(0)&v.eq(np.floor(v)))

def minutes(x):
    q=x.astype("string").str.strip().str.extract(r"^([01]?\d|2[0-3]):([0-5]\d)$")
    return pd.to_numeric(q[0],errors="coerce")*60+pd.to_numeric(q[1],errors="coerce")

def prepare(s,i,f):
    s=s.copy();i=i.copy();f=f.copy()
    if s.sample_id.isna().any() or s.sample_id.duplicated().any():
        raise ValueError("sample keys")
    for t in (i,f):
        if t.occurrence_id.isna().any() or t.occurrence_id.duplicated().any():raise ValueError("occurrence keys")
        if t.sample_id.isna().any():raise ValueError("missing occurrence sample key")
    if not set(i.sample_id)<=set(s.sample_id):raise ValueError("orphan insect occurrences")
    # The pinned source has 11 flower rows from nine 2017 sample IDs with
    # no parent in the samples table. Keep the source denominator and an
    # exclusion audit; do not infer a location, create a sample, or impute
    # flowers for any observed trap. Insect joins remain strict.
    source_flower_rows=len(f)
    unlinked=f.loc[~f.sample_id.isin(s.sample_id)].copy()
    f=f.loc[f.sample_id.isin(s.sample_id)].copy()
    s["year"]=pd.to_numeric(s.year,errors="coerce")
    s["date_parsed"]=pd.to_datetime(s.date,format="%d/%m/%Y",errors="coerce")
    s["date_valid"]=s.date_parsed.notna()&s.date_parsed.dt.year.eq(s.year)
    s["hours"]=(minutes(s.trap_active_to)-minutes(s.trap_active_from))/60
    s["effort_ok"]=s.date_valid&s.hours.between(5,7)&s.trap_disturbed.astype("string").str.strip().str.lower().eq("no").fillna(False)
    s["control_complete"]=s[list(CONTROL)].notna().all(axis=1)
    i["n"]=nonneg(i["count"])
    # Per the pinned metadata, all occurrence rows are bee or hoverfly
    # specimens with count 1. Any mismatch makes that sample unverified.
    i["group"]=np.where(i.family.eq("Syrphidae"),"hoverflies","bees")
    sy=s.set_index("sample_id").year
    valid_year=pd.to_numeric(i.year,errors="coerce").eq(i.sample_id.map(sy))
    i["valid_specimen"]=i["n"].eq(1)&i.family.isin(FAMILIES)&valid_year
    bad=set(i.loc[~i.valid_specimen,"sample_id"])
    counts=i[i.valid_specimen].groupby(["sample_id","group"])["n"].sum().unstack(fill_value=0).reindex(columns=["bees","hoverflies"],fill_value=0)
    counts=counts.reindex(s.sample_id,fill_value=0)
    for group in ("bees","hoverflies"):
        total=nonneg(s[group])
        s[group+"_total_valid"]=total.notna()
        s[group+"_reconciled"]=total.eq(counts[group].to_numpy())&~s.sample_id.isin(bad)
    # Missing taxonomic labels may indicate incomplete classification;
    # keep the group total reconciled but block named-label comparison.
    label=i.taxon_aggregated.astype("string").str.strip()
    goodlabel=label.notna()&label.ne("").fillna(False)
    badlabel=set(i.loc[~goodlabel,"sample_id"])
    report=[]
    for sp,group in FOCUS.items():
        exact=label.eq(sp).fillna(False)&i.valid_specimen&i["group"].eq(group)
        std=i.taxon_standardised.astype("string").str.strip().eq(sp).fillna(False)
        src=i.taxon_source.astype("string").str.strip().eq(sp).fillna(False)
        named=i.loc[exact].groupby("sample_id")["n"].sum()
        # This zeros only the exact recorded label in a reconciled specimen
        # ledger, not every possible individual of the true biological taxon.
        eligible=s[group+"_reconciled"]&~s.sample_id.isin(badlabel)
        s[sp]=s.sample_id.map(named).fillna(0).where(eligible)
        report.append(dict(species=sp,aggregated_exact_rows=int(exact.sum()),
            standardised_exact_rows=int(std.sum()),source_exact_rows=int(src.sum()),
            named_positive_samples=int(s[sp].gt(0).sum()),named_label_zero_samples=int(s[sp].eq(0).sum()),
            reconciled_named_samples=int(s[sp].notna().sum()),
            source_to_aggregated_labels=sorted(set(label[src|std].dropna().tolist()))[:30]))
    f["n"]=nonneg(f.total_floral_units)
    fy=pd.to_numeric(f.year,errors="coerce").eq(f.sample_id.map(sy))
    valid=f["n"].notna()&f.floral_unit.notna()&f.taxon_source.notna()&fy
    rows=f.groupby("sample_id").size()
    ok=f.assign(valid=valid).groupby("sample_id").valid.all()
    s["flower_rows"]=s.sample_id.map(rows)
    s["flower_complete"]=s.sample_id.map(ok).eq(True)
    # Taxon richness of explicitly recorded flower rows only, not absence
    # or equivalent nectar amount; floral-unit definitions differ by taxon.
    s["flower_taxa"]=s.sample_id.map(f.groupby("sample_id").taxon_source.nunique()).where(s.flower_complete)
    summary=dict(samples=len(s),specimens=len(i),flowers=source_flower_rows,
        linked_flower_rows=len(f),unlinked_flower_rows=len(unlinked),
        unlinked_flower_samples=int(unlinked.sample_id.nunique()),
        unlinked_flower_year_counts={str(k):int(v) for k,v in unlinked.year.fillna("missing").value_counts().items()},
        invalid_specimen_rows=int((~i.valid_specimen).sum()),
        invalid_specimen_samples=len(bad),missing_aggregated_label_rows=int((~goodlabel).sum()),
        date_valid=int(s.date_valid.sum()),effort_valid=int(s.effort_ok.sum()),
        controls_complete=int(s.control_complete.sum()),
        bee_reconciled=int(s.bees_reconciled.sum()),hoverfly_reconciled=int(s.hoverflies_reconciled.sum()),
        flower_recorded_samples=int(s.flower_rows.notna().sum()),flower_complete_samples=int(s.flower_complete.sum()),
        focal=report)
    return s,summary

def visit_units(a,sp):
    dated=a[a.date_valid&a.date_parsed.notna()]
    positive=dated[dated[sp].gt(0)]
    visit=["station","x1km_square","date_parsed"]
    exposure=["station","date_parsed"]
    return dict(dated_samples=len(dated),monad_date_visits=len(dated[visit].drop_duplicates()),
        station_date_units=len(dated[exposure].drop_duplicates()),
        positive_monad_date_visits=len(positive[visit].drop_duplicates()),
        positive_station_date_units=len(positive[exposure].drop_duplicates()))

def count_panels(j):
    panels=[]
    for sp,group in FOCUS.items():
        for scope,a in (("reconciled",j[j[sp].notna()]),
            ("valid_effort",j[j[sp].notna()&j.effort_ok]),
            ("valid_effort_flower_controls",j[j[sp].notna()&j.effort_ok&j.flower_complete&j.control_complete])):
            positive=a[a[sp].gt(0)]
            years=a.groupby("station").year.nunique()
            pair_years=a[["station","year"]].drop_duplicates()
            panels.append(dict(species=sp,scope=scope,samples=len(a),positive_samples=len(positive),
                exact_label_zero_samples=int(a[sp].eq(0).sum()),
                monads=int(a.x1km_square.nunique()),stations=int(a.station.nunique()),
                station_years=len(pair_years),stations_with_3_years=int(years.ge(3).sum()),
                positive_station_years=len(positive[["station","year"]].drop_duplicates()),
                positive_stations=int(positive.station.nunique()),
                max_disjoint_spatial_pairs=int(a.station.nunique()//2),**visit_units(a,sp)))
    return panels

def geometry(s,w,f,previous):
    q=s[s.sample_projection.eq("OSGB")&s.year.between(2017,2023)&s.year.eq(np.floor(s.year))].copy()
    coords=np.array([bng_corner(x) for x in q.x1km_square],float).reshape(-1,3)
    q["east"]=coords[:,0];q["north"]=coords[:,1];q["size"]=coords[:,2]
    q=q[q["size"].eq(1000)&np.isfinite(q[["east","north"]]).all(axis=1)].copy()
    if len(q)!=6688 or len(w)!=237 or w.station.duplicated().any():raise ValueError("V0.43 geometry inputs")
    if f.duplicated(["station","year"]).any():raise ValueError("duplicate weather key")
    out=[]
    for radius in (5,10):
        g=no_dem_geometry(q,w.assign(complete_weather=True),radius*1000,monad=True)
        j=g.merge(f[["station","year"]],on=["station","year"],validate="many_to_one")
        old=next(x for x in previous if x["radius_km"]==radius)
        if (len(g),g.station.nunique(),len(j),j.station.nunique())!=(old["geometry_samples"],old["geometry_stations"],old["archived_same_year_samples"],old["archived_same_year_stations"]):
            raise ValueError("V0.43 exact geometry replay")
        result=dict(radius_km=radius,geometry_samples=len(g),geometry_stations=int(g.station.nunique()),
            geometry_only_pair_ceiling=int(g.station.nunique()//2),archived_samples=len(j),
            archived_stations=int(j.station.nunique()),archived_pair_ceiling=int(j.station.nunique()//2),
            geometry_only_panels=count_panels(g),panels=count_panels(j))
        out.append(result)
    return out
