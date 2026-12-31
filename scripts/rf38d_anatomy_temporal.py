"""RF38D measured Japanese fern leaf anatomy x temporal wetting.
Use RF38C frozen regional predictors and RF37 choice-set subset.
Anatomical traits, not direct drying tolerance or carbon assimilation.
"""
from pathlib import Path
import json,re
import numpy as np,pandas as pd
from sklearn.preprocessing import StandardScaler
from scipy.special import logsumexp
import rf37_fern_traits as r
O=Path("rf38d");O.mkdir(exist_ok=True)
TRAIT=["cellwall_um","mesophyll_um","porosity","chloroplast_surface"]
def measured():
    a=pd.read_csv("anatomy/table_0.csv",header=None,dtype=str);b=pd.read_csv("anatomy/table_1.csv",header=None,dtype=str)
    m=pd.read_csv("anatomy/exact_taxon_matches.csv")
    m=m[(m.table==0)&(m.col==4)].copy();m["id"]=m.row.map(a[1]);m["age_mya"]=pd.to_numeric(m.row.map(a[7]),errors="coerce")
    b=b[pd.to_numeric(b[1],errors="coerce").notna()].copy()
    assert len(b)==66 and b[1].is_unique
    z=m.merge(b,left_on="id",right_on=1,validate="1:1")
    # Table S2 cells report means (SD); extract only first number, never infer
    # absent anatomical structures or convert them to zero.
    for col,name in zip([2,3,4,5],TRAIT):
        z[name]=pd.to_numeric(z[col].str.extract(r"^\s*([0-9]+(?:\.[0-9]+)?)")[0],errors="coerce")
    t=z.set_index("taxon")[["source_label","japan_occurrence_grids","age_mya",*TRAIT]].dropna()
    assert t.index.is_unique
    valid=t.porosity.between(0,1)&(t[[x for x in TRAIT if x!="porosity"]]>0).all(axis=1)
    t[~valid].to_csv(O/"invalid_source_values_excluded.csv")
    print("invalid published trait bounds",t[~valid].to_string(),flush=True)
    t=t[valid].copy()
    t.to_csv(O/"measured_traits.csv")
    return t
def design(g,t,I,J,tr,cols,anatomy):
    x=StandardScaler().fit(g.iloc[np.unique(I[tr])][cols]).transform(g[cols])[I]
    x=x-x[:,[0]]
    v=t[r.TRAITS].to_numpy()[J]
    # Include published divergence-time proxy in every arm, then quantitative
    # anatomy in the expanded arms. Scaling is fold-specific, no outcome use.
    names=["age_mya"]+(TRAIT if anatomy else [])
    z=t[names].to_numpy(float).copy()
    for i,name in enumerate(names):
        if name!="porosity":z[:,i]=np.log1p(z[:,i])
    sc=StandardScaler().fit(z[np.unique(J[tr])])
    w=np.clip(sc.transform(z[J]),-3,3)
    v=np.concatenate([v,w],axis=1)
    return np.concatenate([x,(x[:,:,:,None]*v[:,None,None,:]).reshape(len(J),4,-1)],axis=2).astype(np.float32)
def main():
    G=pd.read_csv("temporal/regional_metrics.csv");P=pd.read_csv("prep/grids.csv");assert np.array_equal(G.k,P.k)
    T=pd.read_csv("prep/traits.csv",index_col=0).join(measured())
    a=np.load("prep/choices.npz");I=a["I"];J=a["J"]
    ok=T[["age_mya",*TRAIT]].notna().all(axis=1).to_numpy()[J]
    I=I[ok];J=J[ok];assert len(I)>500 and len(np.unique(J))>=25
    # Remove unused taxa, preserve index mapping.
    ix,JJ=np.unique(J,return_inverse=True);T=T.iloc[ix];J=JJ
    print("RF38D coverage",len(I),len(T),"taxa",int(T.filmy.sum()),"filmy species",flush=True)
    common=r.BASE+r.A+r.S+r.H+r.D
    weather=["rain_frac","vpd_mean","sw_mean","temp_mean","rain_wetlight","rain_dry48"]
    C=common+weather;m=["wetlight","dry24","dry48","drygap"]
    Sh=["shuffle_"+x for x in m];Ac=["actual_"+x for x in m];De=["delta_"+x for x in m]
    arms={"morph_weather":(C,False),"morph_shuffle":(C+Sh,False),"morph_chronology":(C+Ac,False),
          "anatomy_weather":(C,True),"anatomy_shuffle":(C+Sh,True),"anatomy_chronology":(C+Ac,True),"anatomy_increment":(C+Sh+De,True)}
    block=G.block.to_numpy()[I[:,0]];gen=np.array([x.split("_")[0] for x in T.index])[J]
    rows=[]
    b=r.folds(block);a=r.folds(gen)
    for mode in ["region","genus","joint"]:
        if mode=="joint":
            fs=[]
            for _,br in b:
                for _,gt in a:
                    l=np.isin(block,block[br]);k=np.isin(gen,gen[gt]);tr=np.flatnonzero(~l&~k);te=np.flatnonzero(l&k)
                    if len(te):fs.append((tr,te))
        else:fs=b if mode=="region" else a
        pred={k:np.full(len(I),np.nan) for k in arms};rank={k:np.full(len(I),np.nan) for k in arms}
        for f,(tr,te) in enumerate(fs):
            if mode in ["region","joint"]:assert not set(block[tr])&set(block[te])
            if mode in ["genus","joint"]:assert not set(gen[tr])&set(gen[te])
            for name,(cols,anatomy) in arms.items():
                z=design(G,T,I,J,tr,cols,anatomy);co=r.fit(z[tr],r.weights(J[tr]));u=z[te]@co
                pred[name][te]=logsumexp(u,axis=1);rank[name][te]=((u[:,1:]<0)+.5*(u[:,1:]==0)).mean(1)
            print("RF38D",mode,f,len(tr),len(te),flush=True)
        assert all(np.isfinite(x).all() for x in pred.values())
        w=r.weights(J);groups=gen if mode=="genus" else block
        for name in arms:
            d=pred[name]-pred["anatomy_shuffle"];lo,hi=r.bootstrap(d,groups,w)
            rows.append(dict(mode=mode,arm=name,sets=len(I),species=len(T),genera=len(set(gen)),nll=w@pred[name],rank=w@rank[name],delta_anatomy_shuffle=w@d,lo=lo,hi=hi))
    s=pd.DataFrame(rows);s.to_csv(O/"scores.csv",index=False);print(s.round(5).to_string(index=False))
    (O/"decision.json").write_text(json.dumps(dict(source="10.1093/aob/mcad025",source_run=52946633614,temporal_run=52946546323,choice_sets=len(I),taxa=len(T),filmy_taxa=int(T.filmy.sum()),product_modified=False,limitations="Measured leaf anatomy not actual drought resistance, two filmy species only; age control not a full phylogenetic covariance model. Reconstructed fog and proxy wetness, not observed leaf wetness or carbon; exact taxon matches without synonym imputation."),indent=2))
if __name__=="__main__":main()
