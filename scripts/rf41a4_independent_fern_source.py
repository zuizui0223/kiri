"""RF41A independent post-atlas iNaturalist/GBIF fern observations.
All GBIF human-observation datasets, exact accepted species names, known
accuracy <=500m, 2023-26; no coordinate export. Product unchanged.
"""
from pathlib import Path
import json,hashlib,time
from concurrent.futures import ThreadPoolExecutor
import numpy as np,pandas as pd,requests
import geopandas as gp
from pyproj import Transformer
import rf37_fern_traits as r
O=Path("rf41");O.mkdir(exist_ok=True)
GBIF="https://api.gbif.org/v1/"
DATASET="50c9509d-22c7-4a22-a47d-8c48425ef4a7"
def get(path,params):
    for i in range(6):
        try:
            q=requests.get(GBIF+path,params=params,headers={"User-Agent":"Kiri fern ecological validation https://github.com/zuizui0223/kiri"},timeout=90)
            if q.status_code in [429,500,502,503,504]:time.sleep(2**i);continue
            q.raise_for_status();return q.json()
        except requests.RequestException:
            if i==5:raise
            time.sleep(2**i)
    raise RuntimeError("GBIF retrieval failed")
def acquisition():
    match=get("species/match",{"name":"Polypodiopsida","rank":"CLASS"})
    assert match.get("rank")=="CLASS" and match.get("matchType")=="EXACT",match
    key=match["usageKey"];headers=["key","species","speciesKey","scientificName","acceptedScientificName","taxonRank","year","decimalLatitude","decimalLongitude","coordinateUncertaintyInMeters","datasetKey","basisOfRecord","occurrenceStatus"]
    allrows=[];audit=[]
    for y in [2023,2024,2025,2026]:
        p=dict(taxonKey=key,country="JP",basisOfRecord="HUMAN_OBSERVATION",year=y,hasCoordinate="true",hasGeospatialIssue="false",occurrenceStatus="DETECTED",coordinateUncertaintyInMeters="0,500",limit=300,offset=0)
        first=get("occurrence/search",p);n=first["count"];assert n<100000,("split needed",y,n)
        def page(i):
            x=get("occurrence/search",{**p,"offset":i})
            return x["results"]
        a=first["results"]
        with ThreadPoolExecutor(4) as pool:
            for x in pool.map(page,range(300,n,300)):a+=x
        assert len({x["key"] for x in a})==len(a),("duplicate page",y)
        assert abs(len(a)-n)<=2,("incomplete retrieval",y,len(a),n)
        for x in a:allrows.append({k:x.get(k) for k in headers})
        audit.append(dict(year=y,api_count=n,retrieved=len(a)))
        print("GBIF",y,n,len(a),flush=True)
    d=pd.DataFrame(allrows).drop_duplicates("key")
    for c in ["decimalLatitude","decimalLongitude","coordinateUncertaintyInMeters"]:d[c]=pd.to_numeric(d[c],errors="coerce")
    # Explicit source/status filters in API; do not discard rows solely
    # because fields that are already fixed by the query were omitted.
    # Never accept an explicit contradictory value or unknown coordinate accuracy.
    alias=d.acceptedScientificName.fillna(d.scientificName).str.extract(r"^([A-Z][a-zA-Z-]+ [a-z][a-z-]+)\b")[0]
    d["species"]=d.species.fillna(alias.where(d.taxonRank.fillna("SPECIES").isin(["SPECIES","SUBSPECIES","VARIETY","FORM"])))
    checks={"dataset":d.datasetKey.notna(),"human_observation":d.basisOfRecord.eq("HUMAN_OBSERVATION"),"present":d.occurrenceStatus.isin(["PRESENT","DETECTED"]),"species":d.species.notna(),"uncertainty":d.coordinateUncertaintyInMeters.between(0,500),"coordinates":d.decimalLatitude.between(24,46)&d.decimalLongitude.between(122,146)}
    diagnostic={k:{"pass":int(v.sum()),"fail":int((~v).sum())} for k,v in checks.items()}
    diagnostic["missing_fields"]={k:int(d[k].isna().sum()) for k in headers}
    diagnostic["dataset_nonnull_values"]=d.datasetKey.dropna().value_counts().to_dict()
    diagnostic["status_nonnull_values"]=d.occurrenceStatus.dropna().value_counts().to_dict()
    (O/"filter_diagnostic.json").write_text(json.dumps(diagnostic,indent=2,default=str))
    print("GBIF filter audit",diagnostic,flush=True)
    valid=np.logical_and.reduce([v.to_numpy() for v in checks.values()])
    d=d[valid].copy();d["taxon"]=d.species.str.strip().str.replace(" ","_",regex=False)
    (O/"gbif_query.json").write_text(json.dumps(dict(dataset="all GBIF HUMAN_OBSERVATION datasets",source_doi=None,class_match=match,annual_counts=audit,client_valid=len(d),retrieved=int(sum(x["retrieved"] for x in audit)),query="JP, 2023-2026, Polypodiopsida, known uncertainty 0-500 m, hasCoordinate and no geospatial issue, all GBIF human-observation datasets",no_coordinates_exported=True),indent=2,default=str))
    return d
def geometry():
    G=pd.read_csv("prep/grids.csv");S=pd.read_csv("prep/sites.csv")
    shape=gp.read_file("source/japan_ferns_shape_full.gpkg");b=shape.geometry.bounds
    tf=Transformer.from_crs("EPSG:4326",shape.crs,always_xy=True)
    L=np.load("layers/layers.npz");good=L["z"]>=600;i=L["i"][good].astype(int);j=L["j"][good].astype(int)
    assert len(i)==344609
    lat=46-(i+.5)*.005;lon=122+(j+.5)*.005
    x,y=tf.transform(lon,lat)
    d=pd.DataFrame(dict(i=i,j=j,k=r.grid_key(x,y,b.minx.min(),b.miny.min()),z=L["z"][good],w=np.cos(np.deg2rad(lat))))
    for c in ["north1","east1","tpi2","tpi5","relief","sea","tas_jja","pr_jja","d_modis"]:
        d[c]=L[c][good]
    q=r.sample("v12/**/*_fog_by_hour_may-oct.tif",i,j,range(1,9));d[[f"f{k}" for k in range(8)]]=q
    d=d[d.k.isin(G.k)].dropna(subset=["k","z","w",*[f"f{k}" for k in range(8)]]).copy()
    s=[]
    for k,v in d.groupby("k"):
        v=v.sort_values("z",kind="stable")
        for j,ix in enumerate(np.array_split(np.arange(len(v)),3)):
            a=v.iloc[ix].copy();a["stratum"]=j;s.append(a)
            ss=S[(S.k==k)&(S.stratum==j)].iloc[0]
            assert len(a)==ss.pixels
            assert np.allclose(np.average(a[[f"f{n}" for n in range(8)]],axis=0,weights=a.w),ss[[f"f{n}" for n in range(8)]].to_numpy(float),atol=1e-8)
    D=pd.concat(s,ignore_index=True);D=D.merge(S[["site","k","stratum"]],on=["k","stratum"],validate="m:1")
    D["pixel"]=np.arange(len(D));D["block"]=D.k.map(G.set_index("k").block)
    a=r.sample("v12/**/*_fog.tif",D.i.to_numpy(),D.j.to_numpy(),[1,2,3]);D["annual"]=a[:,2];D["warm_minus_cold"]=a[:,0]-a[:,1]
    a=r.sample("v12/**/*_fog_without_rain.tif",D.i.to_numpy(),D.j.to_numpy(),[1,2,3]);D["dry_annual"]=a[:,2]
    D["warm_night_minus_day"]=D[["f0","f1","f2","f7"]].mean(1)-D[["f3","f4","f5"]].mean(1)
    assert D[["i","j"]].duplicated().sum()==0
    return D
def main():
    C=acquisition();D=geometry();G=pd.read_csv("prep/grids.csv");T=pd.read_csv("prep/traits.csv",index_col=0);q=np.load("prep/choices.npz");J=q["J"]
    C["i"]=np.floor((46-C.decimalLatitude)/.005).astype(int)
    C["j"]=np.floor((C.decimalLongitude-122)/.005).astype(int)
    M=C.merge(D[["i","j","pixel","k","site","stratum","block","z"]],on=["i","j"],how="inner",validate="m:1")
    # Retain all contemporary fern observations as sampling background.
    # Exact species names only; fixed atlas choice pool for transfer.
    old=set(T.index[np.unique(J)])
    M=M.sort_values("key").drop_duplicates(["taxon","pixel","year"]).copy()
    M["in_atlas_panel"]=M.taxon.isin(old);M["hymenophyllum"]=M.taxon.str.startswith("Hymenophyllum_")
    coverage=[]
    for name,d in [("nationwide",C),("domain",M),("matched_panel",M[M.in_atlas_panel]),("Hymenophyllum",M[M.hymenophyllum]),("Hymenophyllum_exact_panel",M[M.hymenophyllum&M.in_atlas_panel])]:
        coverage.append(dict(panel=name,records=len(d),taxa=d.taxon.nunique(),grids=d.k.nunique() if "k" in d else None,blocks=d.block.nunique() if "block" in d else None,pixels=d.pixel.nunique() if "pixel" in d else None))
    pd.DataFrame(coverage).to_csv(O/"coverage.csv",index=False);print(pd.DataFrame(coverage).to_string(index=False),flush=True)
    M.groupby(["taxon","k","stratum"],as_index=False).size().to_csv(O/"species_stratum_counts.csv",index=False)
    # Keep only identifiers and region/stratum in audit; no latitude/longitude.
    M[["key","taxon","speciesKey","year","coordinateUncertaintyInMeters","datasetKey","k","stratum","site","block","in_atlas_panel"]].to_csv(O/"record_audit.csv.gz",index=False)
    # Working files omitted from uploaded artifact; pixel index itself is arbitrary.
    P=M[["pixel","taxon","year","key","coordinateUncertaintyInMeters","in_atlas_panel"]].copy()
    P.to_csv("point_records.csv",index=False)
    D=D[D.pixel.isin(P.pixel)].copy().sort_values("pixel")
    D.drop(columns=["i","j"]).to_csv("point_covariates.csv",index=False)
if __name__=="__main__":main()
