"""Post hoc within-site diagnostics. Ties count one half."""
import json
import numpy as np
import pandas as pd
d=pd.read_csv("audit/scores.csv.gz",dtype={"STATION":str})
out={}
d["moist"]=-d.lcl
for panel,q in d.groupby("panel"):
    rows=[]
    for sid,g in q.groupby("STATION"):
        if g.fog.nunique()!=2:
            continue
        yes=g[g.fog==1]
        no=g[g.fog==0]
        r=dict(station=sid,block=g.transfer_block.iloc[0],events=len(yes))
        for k in ["moist","w4050","excess4050","stack_contact","upwind"]:
            dif=yes[k].to_numpy()[:,None]-no[k].to_numpy()[None,:]
            r[k]=float((dif>0).mean()+.5*(dif==0).mean())
        rows.append(r)
        if sid=="57776099999":
            out["case"]={k:[float(yes[k].mean()),float(no[k].mean())] for k in ["moist","w4050","excess4050","lcl","stack_contact","upwind"]}
            out["case"]["auc"]=r
            out["case"]["matched"]={}
            for width in [50,100,200]:
                i,j=np.where(abs(yes.lcl.to_numpy()[:,None]-no.lcl.to_numpy()[None,:])<=width)
                pair=dict(n=len(i),events=len(set(i)),non_events=len(set(j)))
                for v in ["w4050","moist","excess4050"]:
                    diff=yes[v].to_numpy()[i]-no[v].to_numpy()[j]
                    pair[v]=float((diff>0).mean()+.5*(diff==0).mean()) if len(i) else None
                out["case"]["matched"][width]=pair
            out["case"]["event_counts"]=[[int(t.fog.sum()),len(t)] for t in [g[g.excess4050>0],g[g.excess4050==0]]]
    a=pd.DataFrame(rows)
    b,keys=pd.factorize(a.block)
    draw=np.random.default_rng(104).multinomial(len(keys),np.ones(len(keys))/len(keys),size=2000)
    out[panel]=dict(n=len(a),blocks=len(keys))
    for k in ["w4050","excess4050","stack_contact","upwind"]:
        v=draw@np.bincount(b,weights=a[k])/(draw@np.bincount(b))
        out[panel][k]=[float(a[k].mean()),*np.quantile(v,[.025,.975]).tolist(),int((a[k]>.5).sum()),int((a[k]==.5).sum())]
open("check.json","w").write(json.dumps(out,indent=2))
print("CHECK",json.dumps(out,separators=(",",":")))
