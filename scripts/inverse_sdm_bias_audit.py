"""Fixed synthetic audit of observation effort and target-group composition.
No physiological/ecological conclusions from this simulation."""
import argparse,json,pathlib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from kiri.inverse_sdm import synthetic,screen_one

C=["temperature","precipitation"]

def count_beta(cells,focal,other,split):
    good=(cells.split.eq(split).to_numpy()) & (focal+other>0)
    d=cells.loc[good];f=focal[good];o=other[good]
    z=StandardScaler().fit_transform(d[C+["fog"]])
    x=np.column_stack([z[:,:2],z[:,:2]**2,z[:,2],pd.get_dummies(d.block,dtype=float)])
    model=LogisticRegression(C=1.,max_iter=2000)
    model.fit(np.vstack([x,x]),np.r_[np.ones(len(x)),np.zeros(len(x))],
        sample_weight=np.r_[f,o])
    return float(model.coef_[0,4])

def run(out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    scenarios=[("shared_effort_sparse",.15,0.,0.,0.),
               ("shared_effort_dense",1.5,0.,0.,0.),
               ("species_specific_detectability",.4,.8,0.,0.),
               ("background_ecological_response",.4,0.,.8,0.),
               ("true_focal_response",.4,0.,0.,.8)]
    rows=[]
    for j,(name,rate,det,bg,true) in enumerate(scenarios):
        for rep in range(24):
            rng=np.random.default_rng(8400+rep)
            cells,_,_=synthetic(7200+rep)
            z=(cells.fog-cells.fog.mean())/cells.fog.std()
            # Fog-dependent shared effort and additional block-level effort heterogeneity.
            blocks=pd.Categorical(cells.block).codes
            effort=np.exp(.9*z.to_numpy()+rng.normal(0,.45,24)[blocks])
            focal=rng.poisson(rate*effort*np.exp((true+det)*z.to_numpy()))
            other=rng.poisson(3*rate*effort*np.exp(bg*z.to_numpy()))
            use=focal+other>0
            d=cells.loc[use].assign(panel_id="target",species_id="focal",mode="PO",
                y=(focal[use]>0).astype(int))
            r=screen_one(d,C,"synthetic")
            r.update(scenario=name,rep=rep,true_ecological_beta=true,
                     focal_detection_beta=det,background_ecological_beta=bg,
                     record_beta_discovery=count_beta(cells,focal,other,"discovery"),
                     record_beta_validation=count_beta(cells,focal,other,"validation"))
            rows.append(r)
    d=pd.DataFrame(rows);d.to_csv(out/"bias_simulation.csv",index=False)
    summary=[]
    for name,g in d.groupby("scenario",sort=False):
        ok=g[g.status.eq("tested")]
        summary.append(dict(scenario=name,n=len(g),tested=len(ok),
            cell_median_discovery_beta=float(ok.beta_discovery.median()) if len(ok) else None,
            cell_median_validation_beta=float(ok.beta_validation_refit.median()) if len(ok) else None,
            cell_directional_candidates=int(ok.replicated_directional_candidate.eq(True).sum()) if len(ok) else 0,
            record_median_discovery_beta=float(g.record_beta_discovery.median()),
            record_median_validation_beta=float(g.record_beta_validation.median())))
    result=dict(status="synthetic_bias_audit_only",scenarios=summary,
        warning="Record-composition beta is not occupancy; common effort cancellation assumes proportional observation intensity. Differential detection and responding background remain nonidentifiable. No real species tested.")
    (out/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print("BIAS_SUMMARY "+json.dumps(result,allow_nan=False))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",required=True);a=p.parse_args();run(a.out)
