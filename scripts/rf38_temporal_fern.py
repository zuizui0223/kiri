"""RF38: marginal-preserving temporal fog-event reconstruction and fern choice.
3-hour ERA5 samples in four 14-day warm-season windows; reconstructed events,
not observed fog or measured leaf wetness. v1.2 archive remains unchanged.
"""
import sys,json,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from scipy.special import logsumexp
O=Path("rf38");O.mkdir(exist_ok=True)
WINDOWS=["2018-06-08","2018-09-08","2019-06-08","2019-09-08"]
ERA="gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
PL={"z":"geopotential","cc":"fraction_of_cloud_cover","lw":"specific_cloud_liquid_water_content","t":"temperature","q":"specific_humidity"}
SL={"sp":"surface_pressure","tp":"total_precipitation","sw":"surface_solar_radiation_downwards"}
LEVELS=np.array([1000,975,950,925,900,875,850,800,750,700,650,600,550,500])
NSHUFFLE=32
def schedule():
    d=[]
    for w,start in enumerate(WINDOWS):
        for t in pd.date_range(start,periods=14*8,freq="3h"):
            d.append(dict(window=w,hour=t.hour,t=(t-pd.Timedelta(hours=9)).isoformat()))
    return pd.DataFrame(d)
def prep():
    import rf37_fern_traits as r
    import geopandas as gp
    from pyproj import Transformer
    g,c,t=r.prepare()
    h,I,J=r.choices(g,c,t,.30)
    h.to_csv(O/"grids.csv",index=False);t.to_csv(O/"traits.csv")
    np.savez_compressed(O/"choices.npz",I=I,J=J)
    shape=gp.read_file(r.SRC/"japan_ferns_shape_full.gpkg");b=shape.geometry.bounds
    tf=Transformer.from_crs("EPSG:4326",shape.crs,always_xy=True)
    L=np.load("rf36-input/p2-layers/layers.npz")
    good=L["z"]>=600;i=L["i"][good].astype(int);j=L["j"][good].astype(int)
    lat=46-(i+.5)*.005;lon=122+(j+.5)*.005
    x,y=tf.transform(lon,lat)
    d=pd.DataFrame(dict(k=r.grid_key(x,y,b.minx.min(),b.miny.min()),lat=lat,lon=lon,z=L["z"][good],w=np.cos(np.deg2rad(lat))))
    F=r.sample("v12/**/*_fog_by_hour_may-oct.tif",i,j,range(1,9))
    d[[f"f{n}" for n in range(8)]]=F
    d=d[d.k.isin(h.k)].dropna()
    rows=[]
    for k,v in d.groupby("k"):
        v=v.sort_values("z",kind="stable");parts=np.array_split(np.arange(len(v)),3)
        for q,idx in enumerate(parts):
            a=v.iloc[idx];ww=a.w.to_numpy();ww=ww/ww.sum()
            # Exemplar near the tercile weighted mean in geographic position and height.
            la,lo,z=[ww@a[c] for c in ["lat","lon","z"]]
            at=a.iloc[np.argmin(((a.lat-la)*111/8)**2+((a.lon-lo)*111*np.cos(np.deg2rad(la))/8)**2+((a.z-z)/200)**2)]
            row=dict(k=k,stratum=q,lat=at.lat,lon=at.lon,z=at.z,weight=a.w.sum()/v.w.sum(),pixels=len(a))
            row.update({f"f{n}":ww@a[f"f{n}"] for n in range(8)})
            rows.append(row)
    p=pd.DataFrame(rows).sort_values(["k","stratum"]).reset_index(drop=True)
    p["site"]=np.arange(len(p));assert len(p)==len(h)*3 and np.allclose(p.groupby("k").weight.sum(),1)
    p.to_csv(O/"sites.csv",index=False);schedule().to_csv(O/"schedule.csv",index=False)
    # Preserve warm-season hourly marginals using all mountain pixels within each stratum.
    print("RF38 prep",len(h),"grids",len(p),"strata",len(I),"choices",len(set(J)),"taxa",flush=True)
def profiles(V,p,ii,jj):
    # Profile levels in ascending height; nearest ERA5 horizontal cell.
    zz=V["z"][:,ii,jj]/9.80665;cc=V["cc"][:,ii,jj];lw=V["lw"][:,ii,jj]
    tt=V["t"][:,ii,jj];qq=V["q"][:,ii,jj]
    sp=V["sp"][ii,jj];rain=V["tp"][ii,jj];sw=V["sw"][ii,jj]
    score=np.empty(len(p));vp=np.empty(len(p));temp=np.empty(len(p));contact=np.empty(len(p))
    for s,h in enumerate(p.z):
        a=(LEVELS<=sp[s]/100)&np.isfinite(zz[:,s]+cc[:,s]+lw[:,s]+tt[:,s]+qq[:,s])
        z=zz[a,s];cl=cc[a,s];li=lw[a,s]
        if len(z)<4 or np.any(np.diff(z)<=0):raise ValueError("invalid pressure column")
        e=np.r_[z[0]-(z[1]-z[0])/2,(z[:-1]+z[1:])/2,z[-1]+(z[-1]-z[-2])/2]
        on=(cl>=.2)&(li>=1e-5)
        dist=np.maximum(np.maximum(e[:-1]-h,h-e[1:]),0)
        c=cl*np.clip(li/1e-5,0,1)*np.exp(-dist/300)
        # Cloud liquid-weighted proximity differentiates contact from nearby clouds.
        score[s]=max(c);contact[s]=np.any(on&(dist==0))
        # Bound altitude interpolation at the outermost above-surface pressure levels.
        T=np.interp(h,z,tt[a,s]);q=np.interp(h,z,qq[a,s]);P=np.interp(h,z,LEVELS[a])
        temp[s]=T-273.15
        es=.6108*np.exp(17.27*temp[s]/(temp[s]+237.3))
        ev=q*P*.1/(.622+.378*q);vp[s]=max(0,es-ev)
    return np.stack([score,contact,vp,temp,rain,sw],axis=1)
def weather(part,n):
    import xarray as xr
    p=pd.read_csv("prep/sites.csv");s=pd.read_csv("prep/schedule.csv")
    ds=xr.open_zarr(ERA,chunks=None,storage_options={"token":"anon"})
    variables={**PL,**SL}
    assert set(variables.values())<=set(ds.data_vars)
    lat,lon=ds.latitude.values,ds.longitude.values
    ii=np.argmin(abs(lat[:,None]-p.lat.to_numpy()[None,:]),axis=0);jj=np.argmin(abs(lon[:,None]-p.lon.to_numpy()[None,:]),axis=0)
    bi=slice(ii.min(),ii.max()+1);bj=slice(jj.min(),jj.max()+1);ii-=bi.start;jj-=bj.start
    lv=[list(ds.level.values).index(v) for v in LEVELS]
    print("units",[(a,ds[b].attrs.get("units")) for a,b in variables.items()],flush=True)
    units={k:str(ds[v].attrs.get("units","")) for k,v in SL.items()}
    assert units["tp"] in ["m","m of water equivalent"] or "m"==units["tp"].strip(),units
    fac=3600. if "J" in units["sw"] else 1.
    assert "J" in units["sw"] or "W" in units["sw"],units
    def read(ts,key):
        for z in range(4):
            try:
                q=ds[variables[key]].sel(time=np.datetime64(ts)).isel(latitude=bi,longitude=bj)
                if key in PL:q=q.isel(level=lv).transpose("level","latitude","longitude")
                else:q=q.transpose("latitude","longitude")
                v=np.asarray(q.values,dtype=np.float32)
                return key,v
            except Exception as e:print("retry",key,ts,z,str(e)[:120],flush=True);time.sleep(z+1)
        raise RuntimeError(f"ERA5 missing {key} {ts}")
    idx=np.array_split(np.arange(len(s)),n)[part];out=[]
    with ThreadPoolExecutor(8) as pool:
        for i in idx:
            ts=s.t.iloc[i];V=dict(pool.map(lambda k:read(ts,k),variables))
            V["tp"]=np.maximum(0,V["tp"])*1000;V["sw"]=np.maximum(0,V["sw"])/fac
            x=profiles(V,p,ii,jj)
            assert np.isfinite(x).all(),(i,np.sum(~np.isfinite(x)))
            out.append(x)
            print("weather",part,int(i),ts,flush=True)
    Path("wx").mkdir(exist_ok=True)
    np.savez_compressed(f"wx/wx-{part:03}.npz",idx=idx,X=np.stack(out).astype(np.float32))
def allocation(scores,hours,f):
    # Across the sampled warm-season windows, preserve each site's eight
    # released frequency marginals up to nearest-integer rounding (<=0.5 slot).
    wet=np.zeros(len(hours),bool)
    for hr in range(0,24,3):
        idx=np.flatnonzero(hours==hr);n=int(np.rint(len(idx)*f[hr//3]))
        assert 0<=n<=len(idx)
        if n:wet[idx[np.argsort(scores[idx],kind="stable")[-n:]]]=True
        assert abs(wet[idx].sum()-len(idx)*f[hr//3])<=.500001
    return wet
def permute(fog,hour,win,rain,rng):
    # Match the per-window, per-JST-hour frequency and coincident sampled rain.
    # Shuffling changes event sequence and covariance with VPD/light, not volume.
    out=fog.copy()
    for w in np.unique(win):
        for h in range(0,24,3):
            for rr in (False,True):
                a=np.flatnonzero((win==w)&(hour==h)&(rain==rr))
                out[a]=rng.permutation(fog[a]);assert out[a].sum()==fog[a].sum()
    return out
def state(fog,rain,vpd,solar,win,rate=1.):
    # Unitless wetness potential, NOT measured hydration or carbon flux.
    # Sampled rain or reconstructed fog resets the state; drying depends on
    # pressure-profile vapour deficit and sampled incident SW radiation.
    wet=fog|rain
    W=np.empty(len(wet));gap=np.empty(len(wet));dry=0.;s=0.;last=-1
    for i in range(len(wet)):
        if win[i]!=last:s=0.;dry=0.;last=win[i]
        s=1. if wet[i] else s*np.exp(-3*rate*(.05+.2*vpd[i]+.3*solar[i]/1000))
        dry=dry+3 if s<.25 else 0.
        W[i]=s;gap[i]=dry
    # First 48h of each window excluded from derived state metrics (left censor).
    keep=np.ones(len(wet),bool)
    for w in np.unique(win):keep[np.flatnonzero(win==w)[:16]]=False
    q=keep
    return np.array([np.mean(W[q]),np.sum(W[q]*solar[q])/max(np.sum(solar[q]),1),np.mean(gap[q]>=24),np.mean(gap[q]>=48),np.mean(gap[q]),np.mean(fog[q]&~rain[q])])
MET=["wet","wetlight","dry24","dry48","drygap","dryfog"]
def selftest():
    h=np.tile(np.arange(0,24,3),28);w=np.repeat(np.arange(2),112)
    f=np.repeat(.25,8);s=np.sin(np.arange(len(h))*.03)
    a=allocation(s,h,f);assert a.sum()==56
    rain=np.arange(len(h))%13==0
    b=permute(a,h,w,rain,np.random.default_rng(0))
    assert a.sum()==b.sum() and (a&rain).sum()==(b&rain).sum()
    sun=np.where((h>=6)&(h<=15),200.,0.);vp=np.ones(len(h))
    x=state(a,rain,vp,sun,w);y=state(b,rain,vp,sun,w)
    assert np.isfinite(x+y).all() and np.all(x[:4]>=0)
    dense=state(np.ones(len(a),bool),rain,vp,sun,w);assert np.allclose(dense[:2],1) and np.all(dense[2:5]==0)
    print("RF38 selftest passed: marginal preservation, rain-stratified shuffle and state boundaries",flush=True)
def summarize(p,S,X):
    hour=S.hour.to_numpy();win=S.window.to_numpy();rows=[]
    for j,row in enumerate(p.itertuples()):
        sc,ct,vpd,temp,rain,sw=X[:,j,:].T
        rain=rain>=.1;f=np.array([getattr(row,f"f{k}") for k in range(8)])
        fog=allocation(sc,hour,f);rng=np.random.default_rng(3800+j)
        # Fraction reconstructed when physical cloud contact actually occurs.
        # Ranking imposes published frequency, not proof of contact.
        rec=dict(site=row.site,k=row.k,weight=row.weight,rain_frac=rain.mean(),vpd_mean=vpd.mean(),sw_mean=sw.mean(),temp_mean=temp.mean(),
                 reconstructed_fog=fog.mean(),target_fog=f.mean(),cloud_contact=ct.mean(),fog_contact=np.sum(fog*ct)/max(fog.sum(),1))
        sh=[permute(fog,hour,win,rain,rng) for _ in range(NSHUFFLE)]
        for rate,suffix in [(1.,""),(.5,"_slow"),(2.,"_fast")]:
            actual=state(fog,rain,vpd,sw,win,rate)
            null=np.stack([state(a,rain,vpd,sw,win,rate) for a in sh]).mean(0)
            base=state(np.zeros_like(fog),rain,vpd,sw,win,rate)
            for name,a,b,c in zip(MET,actual,null,base):
                rec["actual_"+name+suffix]=a;rec["shuffle_"+name+suffix]=b
                rec["rain_"+name+suffix]=c;rec["delta_"+name+suffix]=a-b
        rows.append(rec)
    return pd.DataFrame(rows)
def evaluate(G,I,J,T,rate):
    import rf37_fern_traits as r
    common=r.BASE+r.A+r.S+r.H+r.D
    weather=["rain_frac","vpd_mean","sw_mean","temp_mean","rain_wetlight"+rate,"rain_dry48"+rate]
    m=["wetlight","dry24","dry48","drygap"]
    Sh=["shuffle_"+x+rate for x in m];Ac=["actual_"+x+rate for x in m];De=["delta_"+x+rate for x in m]
    C=common+weather
    arms={"static":common,"weather":C,"shuffle":C+Sh,"chronology":C+Ac,"increment":C+Sh+De}
    block=G.block.to_numpy()[I[:,0]];gen=np.array([x.split("_")[0] for x in T.index])[J]
    results=[]
    for mode in (["region","genus","joint"] if rate=="" else ["region"]):
        reg=r.folds(block);tax=r.folds(gen)
        if mode=="joint":
            fs=[]
            # Cross all 25 fold pairs: each choice evaluated exactly once, both
            # geographic block and genus excluded from training.
            for _,rt in reg:
                for _,gt in tax:
                    a=np.isin(block,block[rt]);b=np.isin(gen,gen[gt])
                    tr=np.flatnonzero(~a&~b);te=np.flatnonzero(a&b)
                    if len(te):fs.append((tr,te))
        else:fs=reg if mode=="region" else tax
        pred={a:np.full(len(I),np.nan) for a in arms};rank={a:np.full(len(I),np.nan) for a in arms}
        for k,(tr,te) in enumerate(fs):
            if mode in ["region","joint"]:assert not set(block[tr])&set(block[te])
            if mode in ["genus","joint"]:assert not set(gen[tr])&set(gen[te])
            for a,cols in arms.items():
                Z,_=r.design(G,T,I,J,tr,cols,cols)
                co=r.fit(Z[tr],r.weights(J[tr]));u=Z[te]@co
                pred[a][te]=logsumexp(u,axis=1);rank[a][te]=((u[:,1:]<0)+.5*(u[:,1:]==0)).mean(1)
            print("RF38 fit",rate or "central",mode,k,len(tr),len(te),flush=True)
        assert all(np.isfinite(x).all() for x in pred.values())
        for suf,keep in [("all",np.ones(len(I),bool)),("filmy",T.filmy.to_numpy()[J]==1),("nonfilmy",T.filmy.to_numpy()[J]==0)]:
            w=r.weights(J[keep]);group=gen[keep] if mode=="genus" else block[keep]
            for a in arms:
                d=pred[a][keep]-pred["shuffle"][keep];lo,hi=r.bootstrap(d,group,w)
                results.append(dict(sensitivity=rate or "central",mode=mode,subset=suf,arm=a,sets=keep.sum(),taxa=len(set(J[keep])),nll=w@pred[a][keep],rank=w@rank[a][keep],delta_shuffle=w@d,lo=lo,hi=hi))
    return results
def score():
    import glob
    G=pd.read_csv("prep/grids.csv");S=pd.read_csv("prep/schedule.csv");P=pd.read_csv("prep/sites.csv")
    T=pd.read_csv("prep/traits.csv",index_col=0)
    a=np.load("prep/choices.npz");I=a["I"];J=a["J"]
    X=np.full((len(S),len(P),6),np.nan,np.float32);seen=[]
    for f in glob.glob("allwx/**/wx-*.npz",recursive=True):
        q=np.load(f);idx=q["idx"];assert not set(idx)&set(seen);seen.extend(idx);X[idx]=q["X"]
    assert len(seen)==len(S) and np.isfinite(X).all()
    D=summarize(P,S,X);D.to_csv(O/"stratum_metrics.csv",index=False)
    cols=D.columns.difference(["site","k","weight"]);g=D[cols].multiply(D.weight,axis=0).assign(k=D.k).groupby("k").sum()
    # Preserve original choice row order. All source RF37 choice sets unchanged.
    H=G.merge(g,on="k",how="left",sort=False,validate="1:1")
    assert np.array_equal(H.k,G.k) and H[cols].notna().all().all()
    H.to_csv(O/"regional_metrics.csv",index=False)
    res=[]
    for rate in ["","_slow","_fast"]:res.extend(evaluate(H,I,J,T,rate))
    R=pd.DataFrame(res);R.to_csv(O/"scores.csv",index=False);print(R.round(5).to_string(index=False),flush=True)
    (O/"decision.json").write_text(json.dumps(dict(release_sha256="6bff476cf0d16eff5d2312497b961084c8ffe6738164bc3e07bd660fa804a5e9",product_modified=False,windows=WINDOWS,steps=len(S),regions=len(G),strata=len(P),choices=len(I),taxa=len(set(J)),shuffle_repetitions=NSHUFFLE,max_stratum_frequency_difference=float(abs(D.reconstructed_fog-D.target_fog).max()),limitations="Four 14-day warm-season periods, three-hour samples. Pressure-level cloud-contact ranking constrained by published hour marginals (rounded). Rain and SW are sampled previous-hour observations/accumulations, not complete 3h integrals. Three elevation strata, 20km plant occurrence, arbitrary rewetting/drying state, not measured leaf wetness or meteorological validation. Morphological trait interactions only; directly measured physiology too sparse in RF37C. No map modification or trajectory IRL."),indent=2))
if __name__=="__main__":
    m=sys.argv[1]
    if m=="selftest":selftest()
    elif m=="prep":prep()
    elif m=="weather":weather(int(sys.argv[2]),int(sys.argv[3]))
    elif m=="score":score()
    else:raise ValueError(m)
