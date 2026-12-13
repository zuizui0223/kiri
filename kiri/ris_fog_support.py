"""RIS public data support audit. No effect fitting and no inferred absences."""
import numpy as np
import pandas as pd

FOCUS=("Tyria jacobaeae","Orthosia cerasi")

def site_ids(s):
    x=s.astype("string").str.strip()
    ok=x.str.fullmatch(r"[0-9]+(?:\.0+)?").fillna(False)
    return x.where(ok).str.replace(r"\.0+$","",regex=True).str.replace(r"^0+(?=\d+$)","",regex=True)

def unique_keys(d,keys):
    """Remove exact copies; drop all conflicting keys, never pick a value."""
    q=d.dropna(subset=keys).copy()
    n_missing=len(d)-len(q)
    a=q.drop_duplicates()
    conflict=a.duplicated(keys,keep=False)
    r=dict(input_rows=len(d),missing_keys=n_missing,exact_copies=len(q)-len(a),
           conflicting_rows=int(conflict.sum()),retained_rows=int((~conflict).sum()))
    return a.loc[~conflict].copy(),r

def summarize_focal(counts,visits,geometry,weather):
    # Geometry is a diagnostic catchment, not a measurement of historic exposure.
    q=counts.merge(visits[["site","year","completeness"]],on=["site","year"],how="left",validate="many_to_one")
    q=q.merge(geometry[["site","station"]],on="site",how="left",validate="many_to_one")
    q=q.merge(weather[["station","year"]].assign(historical_weather=True),on=["station","year"],how="left",validate="many_to_one")
    rows=[]
    for name in FOCUS:
        a=q[q.species.eq(name)].copy()
        b=a[a.station.notna()]
        c=b[b.historical_weather.eq(True)]
        valid=c[np.isfinite(c.value)&c.value.ge(0)]
        paired=valid.groupby("site").year.nunique().eq(2)
        ids=set(paired[paired].index)
        st=valid[valid.site.isin(ids)].groupby("station").site.nunique()
        rows.append(dict(species=name,explicit_rows=len(a),
            explicit_nonnegative_rows=int((np.isfinite(a.value)&a.value.ge(0)).sum()),
            explicit_zero_rows=int(a.value.eq(0).sum()),positive_rows=int(a.value.gt(0).sum()),
            sites=int(a.site.nunique()),years=int(a.year.nunique()),
            rows_with_visit_metadata=int(a.completeness.notna().sum()),
            geometry_sites=int(b.site.nunique()),geometry_site_years=len(b),
            historical_weather_rows=len(c),historical_weather_sites=int(c.site.nunique()),
            historical_nonnegative_rows=len(valid),
            both_2015_2016_explicit_sites=len(ids),both_years_stations=int(len(st)),
            both_years_stations_two_sites=int(st.ge(2).sum()),
            historical_completeness_counts={str(k):int(v) for k,v in c.completeness.value_counts(dropna=False).items()}))
    return rows
