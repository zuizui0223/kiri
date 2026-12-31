"""Prespecified reduced fern wetness/dry-spell interaction experiment.
Anatomy and filmy status are proxies, not measured tolerance or assimilation.
Choice sets and regularization frozen to RF37; never update v1.2.
"""
from pathlib import Path
import sys,json
import numpy as np,pandas as pd
from scipy.special import logsumexp
from sklearn.preprocessing import StandardScaler
import rf37_fern_traits as r
O=Path("rf39d");O.mkdir(exist_ok=True)
C=r.BASE+r.A+r.S+r.H+r.D
W=["rain_frac","vpd_mean","sw_mean","temp_mean","rain_wetlight","rain_dry48"]
ARMS={"static":([],[]),"weather":([],[]),"shuffle_main":(["shuffle"],[]),"actual_main":(["actual"],[]),
      "shuffle_two":(["shuffle"],[0,1]),"actual_two":(["actual"],[0,1]),
      "actual_dry_only":(["actual"],[0]),"actual_light_only":(["actual"],[1])}
def fit_panel(G,T,I,J,panel,label):
    block=G.block.to_numpy()[I[:,0]];gen=np.array([x.split("_")[0] for x in T.index])[J]
    measured=panel=="lma_narea"
    rows=[];coefs=[]
    reg=r.folds(block);tax=r.folds(gen)
    cols=C+W+["shuffle_dry48","shuffle_wetlight","actual_dry48","actual_wetlight"]
    for mode in ["region","genus","joint"]:
        if mode=="joint":
            fs=[]
            for _,rt in reg:
                for _,gt in tax:
                    a=np.isin(block,block[rt]);b=np.isin(gen,gen[gt]);te=np.flatnonzero(a&b)
                    if len(te):fs.append((np.flatnonzero(~a&~b),te))
        else:fs=reg if mode=="region" else tax
        pred={a:np.full(len(I),np.nan) for a in ARMS};rank={a:np.full(len(I),np.nan) for a in ARMS}
        for f,(tr,te) in enumerate(fs):
            if mode!="genus":assert not set(block[tr])&set(block[te])
            if mode!="region":assert not set(gen[tr])&set(gen[te])
            sc=StandardScaler().fit(G.iloc[np.unique(I[tr])][cols])
            x=sc.transform(G[cols])[I];x=(x-x[:,[0]]).astype(np.float32)
            c=x[:,:,:len(C)];v=T[r.TRAITS].to_numpy()[J].astype(np.float32)
            if measured:
                # Published species-level log traits, not log-transform again.
                a=T[["log_lma","log_narea"]].to_numpy(float)
                inter=np.clip(StandardScaler().fit(a[np.unique(J[tr])]).transform(a)[J],-3,3).astype(np.float32)
            else:inter=np.repeat(T.filmy.to_numpy()[J,None],2,axis=1)
            base=np.concatenate([c,(c[:,:,:,None]*v[:,None,None,:]).reshape(len(I),4,-1)],axis=2).astype(np.float32)
            w=x[:,:,len(C):len(C)+len(W)]
            for name,(temp,idx) in ARMS.items():
                z=[base]
                if name!="static":z.append(w)
                if temp:
                    m=x[:,:,[-4,-3] if temp[0]=="shuffle" else [-2,-1]]
                    z.append(m)
                    if idx:z.append(m[:,:,idx]*inter[:,None,idx])
                Z=np.ascontiguousarray(np.concatenate(z,axis=2),dtype=np.float32)
                co=r.fit(Z[tr],r.weights(J[tr]));u=Z[te]@co
                pred[name][te]=logsumexp(u,axis=1);rank[name][te]=((u[:,1:]<0)+.5*(u[:,1:]==0)).mean(1)
                if idx:
                    for i,val in zip(idx,co[-len(idx):]):coefs.append(dict(period=label,panel=panel,mode=mode,fold=f,arm=name,term=["dry48","wetlight"][i],coef=val))
            print(label,panel,mode,f,len(tr),len(te),flush=True)
        assert all(np.isfinite(x).all() for x in pred.values())
        groups=gen if mode=="genus" else block
        subsets=[("all",np.ones(len(I),bool))]
        if not measured:subsets.append(("filmy",T.filmy.to_numpy()[J]==1))
        for subset,k in subsets:
            w=r.weights(J[k])
            for name in ARMS:
                d=pred[name][k]-pred["shuffle_two"][k];lo,hi=r.bootstrap(d,groups[k],w)
                rows.append(dict(period=label,panel=panel,mode=mode,subset=subset,arm=name,sets=k.sum(),taxa=len(set(J[k])),nll=w@pred[name][k],rank=w@rank[name][k],delta_weather=w@(pred[name][k]-pred["weather"][k]),delta_shuffle_two=w@d,lo=lo,hi=hi,delta_actual_main=w@(pred[name][k]-pred["actual_main"][k])))
    return rows,coefs
def main(paths):
    P=pd.read_csv("prep/grids.csv");T=pd.read_csv("prep/traits.csv",index_col=0)
    q=np.load("prep/choices.npz");I=q["I"];J=q["J"]
    d=pd.read_excel("source/zenodo345-Table_S2.xlsx",sheet_name="Table S2")
    assert len(d)==345
    d["taxon"]=d["Species (FOC)"].str.strip().str.replace(" ","_",regex=False)
    assert d.taxon.is_unique
    d=d.set_index("taxon").rename(columns={"log LMA (g m-2)":"log_lma","log Narea (mg m-2)":"log_narea"})
    d=d[["Species (FOC)","log_lma","log_narea","Family (PPG I)","Growth form"]].copy()
    for c in ["log_lma","log_narea"]:d[c]=pd.to_numeric(d[c],errors="coerce")
    A=T.join(d);k=A[["log_lma","log_narea"]].notna().all(axis=1).to_numpy()[J]
    ix,jj=np.unique(J[k],return_inverse=True)
    assert len(ix)==89 and k.sum()==2478
    A.iloc[ix].to_csv(O/"measured_traits.csv")
    rows=[];coefs=[]
    for path in paths:
        G=pd.read_csv(path);assert np.array_equal(G.k,P.k)
        a,b=fit_panel(G,A.iloc[ix],I[k],jj,"lma_narea",Path(path).stem);rows+=a;coefs+=b
        pd.DataFrame(rows).to_csv(O/"scores.csv",index=False)
        pd.DataFrame(coefs).to_csv(O/"coefficients.csv",index=False)
    (O/"decision.json").write_text(json.dumps(dict(source="10.5281/zenodo.3987671",published_species=len(d),exact_numeric_matches=int(A.log_lma.notna().sum()),panel_taxa=len(ix),choice_sets=int(k.sum()),product_modified=False,primary="joint held-out region/genus; actual_two versus weather, actual_main and shuffle_two",limitations="Measured LMA and leaf N area, not drought tolerance or photosynthetic rates; measured in China, possible population differences; species-level exact-name transfer only. No use as fog labels."),indent=2))
if __name__=="__main__":main(sys.argv[1:])
