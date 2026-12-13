"""Raster-free optimistic ceilings for the frozen V0.28 survey design.

Drop only raster-dependent restrictions to construct a superset of its graph.
No species response fitted and no pair is promoted to an eligible contrast.
"""
import argparse,itertools,json,pathlib,tempfile
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from pyproj import Transformer
from kiri.splot_station_support import xyz,R
from kiri.fog_climate_contrast import distance
from kiri.fog_pair_capacity import matching,evaluate_edges,restrict
from kiri.fog_monitoring import complete_indices
from scripts.uk_expanded_station_support import survey_geometry
from scripts.uk_monitoring_fog import acquire_tables,ids
from scripts.uk_expanded_pair_capacity import inventory_capacity

YEARS=["2021","2022","2023","2024"]

def no_dem_geometry(s,w,radius,monad=False):
    q=s.copy()
    if monad:
        tr=Transformer.from_crs(27700,4326,always_xy=True)
        q["lon"],q["lat"]=tr.transform(q.east.to_numpy()+500,q.north.to_numpy()+500)
        center=xyz(q.lat,q.lon)
        corners=[]
        for dx,dy in ((0,0),(1000,0),(0,1000),(1000,1000)):
            lon,lat=tr.transform(q.east.to_numpy()+dx,q.north.to_numpy()+dy)
            corners.append(2*R*np.arcsin(np.minimum(1,np.linalg.norm(xyz(lat,lon)-center,axis=1)/2)))
        bound=np.max(np.stack(corners),axis=0)+20
        precise=np.isfinite(bound)
    else:
        center=xyz(q.lat,q.lon);bound=q.uncertainty.to_numpy(float)
        precise=np.isfinite(bound)&(bound<=500)
    dist,ix=cKDTree(xyz(w.lat,w.lon)).query(center,k=2)
    m=2*R*np.arcsin(np.minimum(1,dist/2))
    q["station"]=w.station.to_numpy()[ix[:,0]]
    keep=precise&(m[:,0]+bound<=radius)&(m[:,1]-m[:,0]>2*bound)&w.complete_weather.to_numpy(bool)[ix[:,0]]
    return q.loc[keep].copy()

def weather_graph(w):
    e=[]
    for a,b in itertools.combinations(w[w.complete_weather].sort_values("station").itertuples(index=False),2):
        km=distance(a.lat,a.lon,b.lat,b.lon);z=abs(a.elevation-b.elevation)
        if 20<=km<=200 and z<=100:
            e.append(dict(a=a.station,b=b.station,distance_km=km,elevation_gap_m=z,cost=km/200+z/100))
    return evaluate_edges(w,pd.DataFrame(e,columns=["a","b","distance_km","elevation_gap_m","cost"]))

def capacity(wide,sites,edges):
    q=wide[["site","sp"]].merge(sites[["site","station"]],on="site",validate="many_to_one")
    if q.duplicated(["site","sp"]).any():raise ValueError("duplicate site-taxon")
    count=q.groupby(["sp","station"]).site.nunique().reset_index(name="n")
    rows=[]
    for sp,g in count.groupby("sp",sort=True):
        ids=set(g.loc[g.n.ge(2),"station"])
        z=restrict(edges,ids)
        rows.append(dict(sp=str(sp),station_count=len(ids),unrestricted_pair_ceiling=len(ids)//2,
            geography_pair_ceiling=len(matching(z)),stable_fog_pair_ceiling=len(matching(z[z.stable]))))
    return pd.DataFrame(rows,columns=["sp","station_count","unrestricted_pair_ceiling","geography_pair_ceiling","stable_fog_pair_ceiling"])

def run(stationpath,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    w=pd.read_csv(stationpath,dtype={"station":str})
    if len(w)!=237 or w.station.duplicated().any():raise ValueError("expanded roster")
    w["complete_weather"]=w[YEARS].notna().all(axis=1)
    if int(w.complete_weather.sum())!=115:raise ValueError("complete weather count")
    e=weather_graph(w)
    if (len(e),int(e.stable.sum()),len(matching(e)),len(matching(e[e.stable])))!=(985,771,56,56):
        raise ValueError("archived weather-only ceiling replay")
    weather=dict(stations=115,edges=len(e),stable_edges=int(e.stable.sum()),max_pairs=len(matching(e)),
        max_stable_pairs=len(matching(e[e.stable])))
    print("CEILING_WEATHER "+json.dumps(weather),flush=True)
    allrows=[];panels=[];plantrows=[];plant=[]
    with tempfile.TemporaryDirectory() as tmp:
        p=pathlib.Path(tmp);q,b=survey_geometry(p)
        t,um=acquire_tables("ukbms_indices",p)
        x=t["ukbmssiteindices2024.csv"].rename(columns={"SITE_CODE":"site","SPECIES_CODE":"sp","YEAR":"year","SITE_INDEX":"value","SPECIES":"name"})
        x["site"]=ids(x.site);x["year"]=pd.to_numeric(x.year,errors="coerce");x["value"]=pd.to_numeric(x.value,errors="coerce")
        wide=complete_indices(x)
        if len(wide)!=11853:raise ValueError("complete-index denominator")
        names=x.groupby("sp").name.agg(lambda a:sorted(set(a.dropna()))[0] if a.notna().any() else None).to_dict()
        recent=x[x.year.isin([2021,2022,2023,2024])&x.value.ge(0)&np.isfinite(x.value)]
        multi=recent.groupby(["site","year"]).sp.nunique().unstack().reindex(columns=[2021,2022,2023,2024]).fillna(0).ge(10).all(axis=1)
        b["multi"]=b.site.map(multi).eq(True)&pd.to_numeric(b.Length,errors="coerce").gt(0)&pd.to_numeric(b.N_sections,errors="coerce").gt(0)
        t,nm=acquire_tables("npms",p);attrs=t["sampleattributes_2015to2025.csv"]
        for radius,old_sites,old_complete,old_inv in [(5,121,38,180),(10,456,115,398)]:
            s=no_dem_geometry(b,w,radius*1000)
            n=no_dem_geometry(q,w,radius*1000,True)
            if len(s)<old_sites or int(s.site.isin(wide.site).sum())<old_complete or int(n.survey_id.eq("154").sum())<old_inv:
                raise ValueError("upper bound fails previous actual geometry counts")
            for scope in ("multispecies_transect_like","all_ukbms"):
                a=s[s.multi] if scope.startswith("multi") else s
                d=capacity(wide,a,e)
                d["species_name"]=d.sp.map(names);d["radius_km"]=radius;d["scope"]=scope
                allrows.append(d)
                r=dict(radius_km=radius,scope=scope,optimistic_sites=len(a),
                    complete_index_sites=int(a.site.isin(wide.site).sum()),taxa=len(d),
                    taxa_unrestricted_six=int(d.unrestricted_pair_ceiling.ge(6).sum()),
                    taxa_geography_six=int(d.geography_pair_ceiling.ge(6).sum()),
                    taxa_stable_six=int(d.stable_fog_pair_ceiling.ge(6).sum()),
                    maximum_stable_pairs=int(d.stable_fog_pair_ceiling.max()) if len(d) else 0)
                panels.append(r);print("CEILING_PANEL "+json.dumps(r),flush=True)
            v=inventory_capacity(n,attrs,e,e.iloc[:0])
            plantrows.extend(dict(radius_km=radius,**z) for z in v)
            r=dict(radius_km=radius,optimistic_inventory_visits=int(n.survey_id.eq("154").sum()),
                habitat_seasons=len(v),maximum_stable_pairs=max((z["maximum_stable_pairs"] for z in v),default=0))
            plant.append(r);print("CEILING_NPMS "+json.dumps(r),flush=True)
    pd.concat(allrows,ignore_index=True).to_csv(out/"species_optimistic_capacity.csv",index=False)
    pd.DataFrame(plantrows).to_csv(out/"npms_optimistic_capacity.csv",index=False)
    report=dict(status="necessary_conditions_only_optimistic_pair_ceiling",weather=weather,panels=panels,npms=plant,
        source_runs=[49048072597,49045897754],survey_attribution=[um["attribution"],nm["attribution"]],
        warning="Upper bound only: omit temperature, precipitation, seasonal climate and plot/route DEM restrictions, retain original nearest assignment, positional containment/ambiguity, 20-200km and station elevation gap <=100m, stable observed fog and original biological support. Every admissible V0.28 pair is a subset of these edges. A ceiling below six rules out the original design on this cohort; a ceiling >=six does not establish actual support or biological response. No raster substitutes, no fitted effects, no raw survey IDs or coordinates exported.")
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print("CEILING_SUMMARY "+json.dumps(report,allow_nan=False),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--stations",required=True);p.add_argument("--out",required=True)
    a=p.parse_args();run(a.stations,a.out)
