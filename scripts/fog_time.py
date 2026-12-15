"""Matched surface history and signed terrain ascent ablations on Kiri's regional CNN."""
import sys,json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,average_precision_score
from scripts.fog_wind import assemble,wide_windows,make_images,FS,calibrator,apply_cal,counts

from scripts.fog_cnn import load, outside, supported, prepare, Fusion
from scripts.fog_transfer import overlap, monotone_prior, prior_margin, PROXY

CASES=["96207099999","60010099999","98328099999","57776099999"]
MODES=["base","history","slope","both","rotated"]


def gradients(grid):
    # Average local plane slopes over three circular supports. Rows point south.
    j,i=np.meshgrid(np.arange(-48,49),np.arange(-48,49))
    x,y=90*j,-90*i
    output=[]
    for radius in [540,1620,4050]:
        sel=x*x+y*y<=radius**2
        wx,wy=x[sel],y[sel]
        h=grid[:,sel]
        output.append(np.column_stack([h@wx/(wx@wx),h@wy/(wy@wy)]))
    return np.stack(output,axis=1)


def series(f,z,n):
    j,i=np.meshgrid(np.arange(-48,49),np.arange(-48,49))
    check=gradients((9*j-18*i)[None])
    np.testing.assert_allclose(check[0],np.tile([.1,.2],(3,1)))
    slope=gradients(z.numpy())[f.tid.to_numpy()]
    keys=["slot","era5_native_lat","era5_native_lon"]
    h=pd.concat([pd.read_csv(f"history/lag{i}.csv.gz") for i in range(8)],ignore_index=True)
    h.slot=pd.to_datetime(h.slot,utc=True)
    h=h.set_index(keys,verify_integrity=True)
    cols=["surface_t_K","surface_td_K","u10","v10"]
    parts=[]
    for lag in [12,6,0]:
        q=f[keys].assign(slot=f.slot-pd.Timedelta(hours=lag))
        w=h.loc[pd.MultiIndex.from_frame(q)] if lag else f
        parts.append(w[cols].to_numpy(float))
    x=np.stack(parts,axis=1)
    assert np.isfinite(x).all() and x.shape==(len(f),3,4)
    np.testing.assert_allclose(np.hypot(x[:,2,2],x[:,2,3]),f.wind10_ms,atol=1e-5)
    x[:,:,1]=x[:,:,0]-x[:,:,1]
    np.testing.assert_allclose(x[:,2,1],f.surface_depression_K,atol=1e-4)
    # Two successive 6h changes, no lagged labels.
    delta=np.diff(x,axis=1)
    u,v=x[:,2,2:4].T
    up=u[:,None]*slope[:,:,0]+v[:,None]*slope[:,:,1]
    across=-v[:,None]*slope[:,:,0]+u[:,None]*slope[:,:,1]
    def scale(a):
        m=a[:n].mean(axis=0)
        sd=a[:n].std(axis=0).clip(1e-6)
        return torch.tensor(((a-m)/sd).clip(-4,4),dtype=torch.float32)
    return scale(delta).transpose(1,2),scale(up),scale(across)


class Extension(nn.Module):
    def __init__(self):
        super().__init__()
        self.changes=nn.Sequential(nn.Conv1d(4,6,2,bias=False),nn.Tanh(),nn.Flatten(),
                                   nn.Linear(6,1,bias=False))
        self.ascent=nn.Sequential(nn.Linear(3,4,bias=False),nn.Tanh(),nn.Linear(4,1,bias=False))
        nn.init.zeros_(self.changes[-1].weight)
        nn.init.zeros_(self.ascent[-1].weight)

    def forward(self,d,w):
        return (self.changes(d)+self.ascent(w)).flatten()


def fit(tr,ca,te,z,v):
    frames = pd.concat([tr,ca,te])
    prior = monotone_prior(tr[PROXY],tr.fog) 
    offset = torch.tensor(prior_margin(frames,prior),dtype=torch.float32)
    scores0 = prior_margin(ca,prior)
    pred = {"physical":apply_cal(calibrator(scores0,ca.fog),prior_margin(te,prior))}
    a = v[tr.index]
    col = (v[frames.index]-a.mean(axis=(0,2),keepdims=True))/a.std(axis=(0,2),keepdims=True).clip(1e-5)
    col = torch.tensor(col.clip(-8,8),dtype=torch.float32)
    pp = make_pipeline(SimpleImputer(strategy="median",add_indicator=True,
                                    keep_empty_features=True),StandardScaler()).fit(tr[FS])
    x = torch.tensor(pp.transform(frames[FS]).clip(-8,8),dtype=torch.float32)
    y = torch.tensor(tr.fog.to_numpy(float),dtype=torch.float32)
    images = make_images(frames,z,"north")
    meta = {"training":counts(tr),"calibration":counts(ca)}
    dt,up,across=series(frames,z,len(tr))
    cloud=overlap(images,v[frames.index],100)
    for mode in MODES:
        changes=dt if mode in ["history","both","rotated"] else torch.zeros_like(dt)
        wind=up if mode in ["slope","both"] else across if mode=="rotated" else torch.zeros_like(up)
        scores=[]
        for seed in (17,39,71):
            torch.manual_seed(seed)
            net=Fusion(x.shape[1])
            net.land[0]=nn.Conv2d(6,4,5,stride=3)
            with torch.random.fork_rng(devices=[]):
                ext=Extension()
            opt=torch.optim.AdamW([*net.parameters(),*ext.parameters()],lr=.002,weight_decay=.01)
            def forward(ix):
                return (offset[ix]+net(x[ix],col[ix],torch.cat([images[ix],cloud[ix]],1),True,True)
                        +ext(changes[ix],wind[ix]))
            for epoch in range(25):
                for ix in torch.randperm(len(tr)).split(256):
                    opt.zero_grad()
                    loss=nn.functional.binary_cross_entropy_with_logits(forward(ix),y[ix])
                    loss.backward()
                    opt.step()
            with torch.no_grad():
                scores.append(torch.cat([forward(ix) for ix in torch.arange(len(tr),len(x)).split(512)]).numpy())
        inputs=np.column_stack([np.r_[scores0,prior_margin(te,prior)],np.mean(scores,axis=0)])
        m=LogisticRegression(C=1.,max_iter=1000,tol=1e-8).fit(inputs[:len(ca)],ca.fog)
        pred[mode]=m.predict_proba(inputs[len(ca):])[:,1]
        meta[mode]=[float(m.intercept_[0]),*m.coef_[0].tolist()]
        print("FIT",mode,flush=True)
    return pred,meta


def measure(t,refs,panel,regime):
    keep=~t.STATION.isin(CASES)
    names=["physical"]+MODES
    r=dict(n=len(t),events=int(t.fog.sum()),sites=t.STATION.nunique(),retained=int(keep.sum()),
           remaining_events=int(t.loc[keep,"fog"].sum()))
    for k in names:
        err=(t[k]-t.fog)**2
        r[k]=[float(err.mean()),float(err[keep].mean()),float(roc_auc_score(t.fog,t[k])),
              float(average_precision_score(t.fog,t[k])),float(err[t.fog==0].mean()),float(err[t.fog==1].mean())]
    for label,g,field in [("block",t,"transfer_block"),("day",t,"day"),("omit",t[keep],"transfer_block")]:
        b,u=pd.factorize(g[field])
        W=np.random.default_rng(1729).multinomial(len(u),np.full(len(u),1/len(u)),size=2000)
        denom=W@np.bincount(b)
        ci={}
        for k,j in [("base","history"),("base","slope"),("base","both"),("history","both"),("rotated","both")]:
            diff=(g[k]-g.fog)**2-(g[j]-g.fog)**2
            samples=W@np.bincount(b,weights=diff)/denom
            ci[k+"_"+j]=[float(diff.mean()),*np.quantile(samples,[.025,.975]).tolist()]
        r[label]=ci
    r["cases"]={str(s):[len(g),int(g.fog.sum()),*g[names].mean().tolist()] for s,g in t[~keep].groupby("STATION")}
    for step in [3,1]:
        ref=refs[(refs.regime==regime)&(refs.step==step)&refs.eligible.eq(True)&
                 refs.source.eq({"extra":"globaltrain","outside":"globaltest"}[panel])]
        a=t.groupby("STATION")[names].mean().join(ref.set_index("STATION")[["events","known"]],how="inner",validate="one_to_one")
        a["rate"]=a.events/a.known
        r[str(step)]=[len(a)]+[float(100*np.sqrt(np.mean((a[k]-a.rate)**2))) for k in names]
        groups=t.groupby("STATION").transfer_block.first().loc[a.index]
        ix,keys=pd.factorize(groups)
        w=np.random.default_rng(583).multinomial(len(keys),np.full(len(keys),1/len(keys)),size=2000)
        den=w@np.bincount(ix)
        boot={}
        sens={}
        for k in names:
            e=(100*(a[k]-a.rate))**2
            boot[k]=np.sqrt(w@np.bincount(ix,weights=e)/den)
            sens[k]=float(np.sqrt(e[~e.index.isin(CASES)].mean()))
        r["annual"+str(step)]={"omit":sens,"ci":{k:np.quantile(boot["base"]-boot[k],[.025,.975]).tolist() for k in MODES[1:]}}
        a.to_csv(f"audit/{panel}{step}.csv")
    return r


def main(regime):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    root=Path("audit")
    root.mkdir(exist_ok=True)
    d,v,_=assemble()
    z=wide_windows(d)
    src=d[d.panel.eq("source")]
    raw=load("data/globaltrain/surface_route_pairs.csv.gz",2024)
    pool=raw[outside(raw)&~raw.STATION.isin(d.STATION)&~raw.transfer_block.isin(src.transfer_block)]
    q=supported(prepare(pool)).copy()
    parts=[np.load(f"extra/profile{i}.npz") for i in range(8)]
    keys=pd.MultiIndex.from_arrays([np.concatenate([p[k] for p in parts]) for k in ("station","stamp")])
    idx=keys.get_indexer(pd.MultiIndex.from_arrays([q.STATION,q.slot.dt.strftime("%Y%m%d%H")]))
    assert (idx>=0).all() and len(set(idx))==len(q)
    u=np.concatenate([p["values"] for p in parts])[idx].astype(float)
    np.testing.assert_allclose(u[:,0,-1],q.era5_lowest_temperature_K,atol=.002)
    np.testing.assert_allclose(u[:,1,-1],q.era5_lowest_height_offset_m,atol=.002)
    u[:,0,:]-=u[:,0,-1:].copy()
    assert np.isfinite(u).all()
    parts=[np.load(f"extra/wide{i}.npz") for i in range(4)]
    ids=pd.Index(np.concatenate([p["station"] for p in parts]))
    j=ids.get_indexer(q.STATION)
    assert (j>=0).all()
    a=np.concatenate([p["values"] for p in parts])
    ok=(np.isfinite(a).mean(axis=(1,2))>=.95)&np.isfinite(a[:,48,48])
    ok &= np.isfinite(a[:,32:65,32:65]).mean(axis=(1,2))>=.95
    q["tid"]=j+len(z)
    q.index=np.arange(len(d),len(d)+len(q))
    z=torch.cat([z,torch.from_numpy(np.nan_to_num(a-a[:,48:49,48:49]))])
    v=np.concatenate([v,u])
    sub=src[src.dsm_ok&src.nominal_illumination.eq(regime)]
    tr,ca=sub[sub.split.eq("train")],sub[sub.split.eq("cal")]
    te=q[ok[j]&q.nominal_illumination.eq(regime)].copy()
    assert not set(te.STATION)&set(d.STATION)
    assert not set(te.transfer_block)&set(src.transfer_block)
    old=d[d.dsm_ok&d.nominal_illumination.eq(regime)&d.panel.eq("outside")]
    te=pd.concat([old,te.assign(panel="extra")])


    tr=tr[~tr.transfer_block.isin(te.transfer_block)&~tr.STATION.isin(te.STATION)]
    ca=ca[~ca.transfer_block.isin(te.transfer_block)&~ca.STATION.isin(te.STATION)]
    assert not pd.concat([tr,ca,te]).duplicated(["STATION","slot"]).any()
    assert not ((set(tr.transfer_block)|set(ca.transfer_block))&set(te.transfer_block))
    assert not ((set(tr.STATION)|set(ca.STATION))&set(te.STATION))
    assert len(te)==dict(night=8970,day=9770)[regime]
    print("ROWS",len(tr),len(ca),len(te),flush=True)
    pred,meta=fit(tr,ca,te,z,v)
    t=te[["panel","STATION","slot","fog","day","transfer_block"]].assign(**pred)
    assert np.isfinite(t[list(pred)]).all().all()
    t.to_csv(root/"predictions.csv.gz",index=False)
    refs=pd.concat([pd.read_csv(f"annual/ref{i}.csv",dtype={"STATION":str}) for i in range(8)])
    for panel,g in t.groupby("panel"):
        r=measure(g,refs,panel,regime)
        meta[panel]=r
        print("RESULT",panel,json.dumps(r,separators=(",",":"),allow_nan=False),flush=True)
    (root/"result.json").write_text(json.dumps(meta,indent=2))


if __name__=="__main__":
    main(sys.argv[1])
