"""Actual AHI / ERA5 / ground visibility collocations on fixed pilot dates.
Not a cloud-top retrieval; AHI day and night differ. No fine-grid pseudo-replicates.
"""
import argparse,datetime as dt,json,pathlib,subprocess,sys,traceback
import numpy as np
import pandas as pd
import xarray as xr
import rasterio as rio
from pyproj import Transformer
from kiri.vertical import adjacent_interpolate
from scripts.japan_weather_pilot import observations
from scipy.stats import spearmanr
SCHEDULE=[dt.datetime(2024,m,1,h,tzinfo=dt.timezone.utc) for m in (1,3,5,7,9,11) for h in (0,18)]
BBOX="129.5,30.0,145.0,45.0"
def nearest(lon,lat,glon,glat):
    ix=np.rint((np.asarray(lon)-glon[0])/.25).astype(int)
    dy=glat[1]-glat[0];iy=np.rint((np.asarray(lat)-glat[0])/dy).astype(int)
    ok=(ix>=0)&(ix<len(glon))&(iy>=0)&(iy<len(glat))
    return np.where(ok,iy*len(glon)+ix,-1)
def model_at_station(q,profile):
    h=profile.height_gpm.values;l=profile.gridmean_lwc_g_m3.values
    c=profile.total_cloud_fraction.values
    glon,glat=profile.lon.values,profile.lat.values
    ids=nearest(q.lon.to_numpy(),q.lat.to_numpy(),glon,glat)
    q["model_column"]=ids
    q["lwc_at_station_height_g_m3"]=np.nan;q["model_cloud_fraction_at_station_height"]=np.nan
    elevname=next((x for x in ("elevation","elev","elevation_m") if x in q),None)
    # IEM field is metres. Missing elevation stays missing, not assumed sea level.
    if elevname is None:return q
    z=pd.to_numeric(q[elevname],errors="coerce").to_numpy()+2.
    for cid in np.unique(ids[ids>=0]):
        mask=ids==cid;i,j=divmod(int(cid),len(glon))
        hh=h[:,i,j][::-1]
        if not np.isfinite(hh).all():continue
        q.loc[mask,"lwc_at_station_height_g_m3"]=adjacent_interpolate(hh,l[:,i,j][::-1],z[mask],max_gap_m=250)
        q.loc[mask,"model_cloud_fraction_at_station_height"]=adjacent_interpolate(hh,c[:,i,j][::-1],z[mask],max_gap_m=250)
    return q
def run(out,profiles=None):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True);ledger=[];stations=[];columns=[]
    ds=xr.open_dataset(profiles) if profiles else None
    for t in SCHEDULE:
        stamp=t.strftime("%Y%m%dT%H%M");p=out/"scans"/stamp
        row=dict(time_utc=t.isoformat(),regime="day" if t.hour==0 else "night",status="failed")
        try:
            subprocess.run([sys.executable,"scripts/ahi_extract.py","--time",t.strftime("%Y-%m-%dT%H:%M:%SZ"),
                 "--bbox",BBOX,"--out",str(p),"--extract"],check=True)
            with rio.open(p/"ahi_features.tif") as f:
                b={name:f.read(i+1) for i,name in enumerate(f.descriptions)}
                for k in ("B07","B13","B15"):
                    if k not in b or not 150<np.nanmedian(b[k])<350:raise ValueError("invalid thermal data")
                d13=b["B13"]-b["B07"];d15=b["B13"]-b["B15"]
                q,url=observations(t.replace(hour=0))
                q["dt_min"]=(q.valid-pd.Timestamp(t)).abs().dt.total_seconds()/60
                q=q[q.dt_min<=20].sort_values(["dt_min","valid"]).drop_duplicates("station").reset_index(drop=True).copy()
                q=q[q.lon.between(129.5,145)&q.lat.between(30,45)].reset_index(drop=True)
                tr=Transformer.from_crs(4326,f.crs,always_xy=True)
                xx,yy=tr.transform(q.lon.to_numpy(),q.lat.to_numpy())
                rr,cc=rio.transform.rowcol(f.transform,xx,yy);rr,cc=np.asarray(rr,dtype=int),np.asarray(cc,dtype=int)
                ok=(rr>=0)&(rr<f.height)&(cc>=0)&(cc<f.width)
                q=q.loc[ok].reset_index(drop=True);rr=rr[ok];cc=cc[ok]
                q["bt104_K"]=b["B13"][rr,cc];q["btd_104_39_K"]=d13[rr,cc];q["btd_104_124_K"]=d15[rr,cc]
                q["slot"]=t.isoformat();q["regime"]=row["regime"];q["source_IEM"]=url
                q["ahi_output_grid_m"]=2000
                if ds is not None:
                    # ERA5 and AHI nominal UTC match; actual scan timing/parallax unresolved.
                    pr=ds.sel(time=np.datetime64(t.replace(tzinfo=None)))
                    q=model_at_station(q,pr)
                    # Aggregate by native .25° model column, not by fine pixels.
                    ri,ci=np.indices(d13.shape);x=f.transform.c+(ci+.5)*f.transform.a;y=f.transform.f+(ri+.5)*f.transform.e
                    tr2=Transformer.from_crs(f.crs,4326,always_xy=True);lo,la=tr2.transform(x,y)
                    ids=nearest(lo,la,pr.lon.values,pr.lat.values)
                    ok=(ids>=0)&np.isfinite(d13)&np.isfinite(d15)&np.isfinite(b["B13"])
                    ncol=len(pr.lon)*len(pr.lat);idv=ids[ok]
                    n=np.bincount(idv,minlength=ncol)
                    def avg(v):
                        su=np.bincount(idv,weights=v[ok],minlength=ncol)
                        return np.divide(su,n,out=np.full(ncol,np.nan),where=n>0)
                    L=pr.gridmean_lwc_g_m3.values
                    C=pr.total_cloud_fraction.values
                    validL=np.isfinite(L).all(axis=0)
                    maxL=np.where(validL,np.max(L,axis=0),np.nan).ravel()
                    maxC=np.where(np.isfinite(C).all(axis=0),np.max(C,axis=0),np.nan).ravel()
                    lo2,la2=np.meshgrid(pr.lon.values,pr.lat.values)
                    a=pd.DataFrame(dict(column_id=np.arange(ncol),lon=lo2.ravel(),lat=la2.ravel(),
                        sampled_ahi_cells=n,btd_104_39_K=avg(d13),btd_104_124_K=avg(d15),
                        bt104_K=avg(b["B13"]),max_lower18_model_lwc_g_m3=maxL,
                        max_lower18_model_cloud_fraction=maxC))
                    a=a[a.sampled_ahi_cells>=5].copy();a["slot"]=t.isoformat();a["regime"]=row["regime"]
                    columns.append(a)
                stations.append(q)
                row.update(status="ok",station_rows=len(q),labelled=int(q.fog.notna().sum()),fog=int((q.fog==1).sum()))
        except Exception as e:row["error"]=repr(e);row["traceback"]=traceback.format_exc()
        ledger.append(row);(out/"ledger.json").write_text(json.dumps(ledger,indent=2));print(json.dumps(row),flush=True)
        # retain metadata and derived tables; remove downloaded raw scan files
        import shutil
        shutil.rmtree(p/"raw",ignore_errors=True)
    if ds is not None:ds.close()
    if not stations:raise RuntimeError("no station/imagery collocations")
    q=pd.concat(stations,ignore_index=True);q.to_csv(out/"station_pairs.csv.gz",index=False)
    groups=q[q.fog.notna()].groupby("regime").fog.agg(["size","sum","mean"])
    groups.to_csv(out/"label_support.csv")
    report=dict(status="actual_ahi_station_collocations_not_calibrated",planned_slots=len(SCHEDULE),
        successful_slots=sum(r["status"]=="ok" for r in ledger),station_rows=len(q),
        labelled=int(q.fog.notna().sum()),fog=int((q.fog==1).sum()),profiles_included=profiles is not None,
        phase_warning="daytime 3.9 µm includes reflected sunlight; day/night not pooled",
        model_scope="lower18 max is modeled liquid amount, not observed low-cloud presence or opacity")
    if columns:
        c=pd.concat(columns,ignore_index=True);c.to_csv(out/"model_column_pairs.csv.gz",index=False)
        outrows=[]
        for (slot,regime),v in c.groupby(["slot","regime"]):
            for feature in ("btd_104_39_K","btd_104_124_K","bt104_K"):
                q0=v[[feature,"max_lower18_model_lwc_g_m3"]].dropna()
                rho=spearmanr(q0.iloc[:,0],q0.iloc[:,1]).statistic if len(q0)>10 and q0.iloc[:,0].nunique()>1 and q0.iloc[:,1].nunique()>1 else np.nan
                outrows.append(dict(slot=slot,regime=regime,feature=feature,n=len(q0),rho=rho))
        pd.DataFrame(outrows).to_csv(out/"per_scene_rank_correlations.csv",index=False)
        report["model_column_rows"]=len(c)
        report["note"]="descriptive agreement, no spatial independence, no validation of model liquid using AHI alone"
    (out/"summary.json").write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
    if report["successful_slots"]<.8*len(SCHEDULE):raise RuntimeError("insufficient actual AHI acquisition")
if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--out",required=True);a.add_argument("--profiles");p=a.parse_args();run(p.out,p.profiles)
