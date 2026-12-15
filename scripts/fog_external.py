"""Evaluate additional 2024 global observations using only the regional 2024 fit."""
from pathlib import Path
import json,sys
import numpy as np
import pandas as pd
import torch
from scripts.fog_cnn import load,outside,supported,prepare,assemble
from scripts.fog_transfer import fit,wide_windows
from scripts.fog_smooth import blend,evaluate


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
    support=dict(raw=len(raw),eligible=len(pool),weather=len(q),tested=len(te),sites=te.STATION.nunique(),
        dates=te.day.nunique(),common_dates=len(set(te.day)&set(sub.day)),events=int(te.fog.sum()),
        positive_sites=te.loc[te.fog.eq(1),"STATION"].nunique(),minimum=float(te.era5_lowest_height_offset_m.min()))
    print("SUPPORT",json.dumps(support),flush=True)
    pred,meta=fit(tr,ca,te,z,v)
    t=blend(te.assign(**pred))
    assert t[["physical","stack_contact","smooth100","hard"]].apply(lambda a:a.between(0,1).all()).all()
    cols=["STATION","slot","transfer_block","day","fog","ELEVATION","era5_lowest_height_offset_m"]
    models=["physical","stack_contact","hard","smooth50","smooth100","smooth200"]
    t[cols+models].to_csv(root/"external.csv.gz",index=False)
    r=evaluate(t,models)
    h=t.era5_lowest_height_offset_m
    r["hard_sites"]=t[h < -500].STATION.nunique()
    r["transition_sites"]=t[h.between(-720,-280)].STATION.nunique()
    r["support"]=support
    r["hard_n"]=int((h < -500).sum())
    r["hard_positive"]=int(t.loc[h < -500,"fog"].sum())
    print("RESULT","extra",json.dumps(r,allow_nan=False,separators=(",",":")))
    (root/"report.json").write_text(json.dumps(r,indent=2,allow_nan=False))


if __name__=="__main__":
    main(sys.argv[1])
