"""RF40C follow-up ablation after RF40A filmy signal.
Same frozen choice sets and training weights. Not independent replication.
Assess paired increment over *weather*, not merely static.
"""
from pathlib import Path
import json
import numpy as np,pandas as pd
from scipy.special import logsumexp
from sklearn.preprocessing import StandardScaler
import rf37_fern_traits as r
from rf40a_fog_opportunity import make_features,residual,centered,fit_offset,C,W,PERS
O=Path("rf40c");O.mkdir(exist_ok=True)
def main():
 F=make_features();G=F["combined"];P=pd.read_csv("prep/grids.csv");assert np.array_equal(G.k,P.k)
 T=pd.read_csv("prep/traits.csv",index_col=0);q=np.load("prep/choices.npz");I=q["I"];J=q["J"]
 block=G.block.to_numpy()[I[:,0]];gen=np.array([k.split("_")[0] for k in T.index])[J];taxa=T.index.to_numpy()[J]
 filmy=T.filmy.to_numpy()[J]==1
 reg=r.folds(block);tax=r.folds(gen)
 A={"mean":[0,1],"tail":[2,3],"dry":[0,2,4],"light":[1,3,5],"mean_trait":[0,1,4,5],"opportunity":[0,1,2,3],"full":[0,1,2,3,4,5]}
 names=["static","weather"]+[p+"_"+a for p in ["actual","shuffle"] for a in A]
 scores=[];pergroup=[];coefs=[]
 for mode in ["region","genus","joint"]:
  if mode=="joint":
   fs=[]
   for _,rr in reg:
    for _,gg in tax:
     a=np.isin(block,block[rr]);b=np.isin(gen,gen[gg]);te=np.flatnonzero(a&b)
     if len(te):fs.append((np.flatnonzero(~a&~b),te))
  else:fs=reg if mode=="region" else tax
  pred={p:{a:np.full(len(I),np.nan) for a in names} for p in PERS}
  for fold,(tr,te) in enumerate(fs):
   train=np.unique(I[tr]);cat=T[r.TRAITS].to_numpy()[J].astype(np.float32);v=cat
   if mode!="genus":assert not set(block[tr])&set(block[te])
   if mode!="region":assert not set(gen[tr])&set(gen[te])
   sc=StandardScaler().fit(G.iloc[train][C])
   c=centered(sc.transform(G[C]).astype(np.float32),I)
   base=np.concatenate([c,(c[:,:,:,None]*v[:,None,None,:]).reshape(len(I),4,-1)],axis=2)
   wt=r.weights(J[tr]);co=r.fit(base[tr],wt);b=base@co
   ww={k:centered(z,I) for k,z in residual(F,train,C,W).items()}
   m=fit_offset(ww["combined"][tr],b[tr],wt);w={p:b+z@m for p,z in ww.items()}
   for p in PERS:
    pred[p]["static"][te]=logsumexp(b[te],axis=1)-b[te,0]
    u=w[p][te];pred[p]["weather"][te]=logsumexp(u,axis=1)-u[:,0]
   for typ in ["actual","shuffle"]:
    y=[f"{typ}_drygain",f"{typ}_lightgain",f"{typ}_drygain_tail",f"{typ}_lightgain_tail"]
    z={k:centered(a,I) for k,a in residual(F,train,C+W,y).items()}
    z={k:np.concatenate([a,a[:,:,:2]*filmy[:,None,None]],axis=2) for k,a in z.items()}
    for name,ix in A.items():
     Z={k:a[:,:,ix] for k,a in z.items()}
     beta=fit_offset(Z["combined"][tr],w["combined"][tr],wt)
     for j,cx in enumerate(ix):coefs.append(dict(mode=mode,fold=fold,arm=typ+"_"+name,term=cx,coef=beta[j]))
     for k in PERS:
      u=w[k][te]+Z[k][te]@beta;pred[k][typ+"_"+name][te]=logsumexp(u,axis=1)-u[:,0]
   print("RF40C",mode,fold,len(tr),len(te),flush=True)
  for p in PERS:
   for subset,k in [("filmy",filmy),("nonfilmy",~filmy),("all",np.ones(len(I),bool))]:
    wt=r.weights(J[k]);group=gen[k] if mode=="genus" else block[k]
    for arm in names:
     x=pred[p][arm][k];assert np.isfinite(x).all()
     d=x-pred[p]["weather"][k];lo,hi=r.bootstrap(d,group,wt)
     v=x-pred[p][arm.replace("actual","shuffle")][k];sl,sh=r.bootstrap(v,group,wt)
     scores.append(dict(mode=mode,period=p,subset=subset,arm=arm,nll=wt@x,delta_weather=wt@d,lo=lo,hi=hi,delta_shuffle=wt@v,shuffle_lo=sl,shuffle_hi=sh,sets=k.sum(),taxa=len(set(J[k]))))
     if p=="combined" and arm=="actual_full" and mode=="joint" and subset=="filmy":
      for typ,gg in [("taxon",taxa[k]),("genus",gen[k]),("region",block[k])]:
       for id in sorted(set(gg)):
        a=gg==id;ww=wt[a]/wt[a].sum()
        pergroup.append(dict(group=typ,id=id,sets=int(a.sum()),delta_weather=ww@d[a],delta_shuffle=ww@v[a]))
  pd.DataFrame(scores).to_csv(O/"scores.csv",index=False);pd.DataFrame(coefs).to_csv(O/"coefficients.csv",index=False)
 pd.DataFrame(pergroup).to_csv(O/"filmy_group_effects.csv",index=False)
 (O/"decision.json").write_text(json.dumps(dict(product_modified=False,primary="joint filmy actual_full minus weather only and shuffle_full; post-RF40A ablation, same data; no claim of independent confirmation",comparison="dry only, light only, mean with two interactions, tail only, opportunity without interactions, full",limits="Same 20km records, simulated wetness, no independent taxonomic stage or temporal biology; yearly predictor sensitivity, not observed annual occurrences"),indent=2))
if __name__=="__main__":main()
