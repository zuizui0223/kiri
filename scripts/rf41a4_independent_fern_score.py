"""Independent GBIF post-atlas transfer and within-grid target-group choices."""
from pathlib import Path
import json
import numpy as np,pandas as pd
from sklearn.preprocessing import StandardScaler
from scipy.special import logsumexp
import rf37_fern_traits as r
from rf40a_fog_opportunity import make_features,residual,centered,fit_offset,C,W
O=Path("rf41");O.mkdir(exist_ok=True)
rng=np.random.default_rng(41)
def labels(T,J):return np.array([x.split("_")[0] for x in T.index])[J]
def evaluate_scores(pred,T,J,block,mode,scale,sites=None):
    g=labels(T,J);h=g=="Hymenophyllum";family=np.isin(g,["Hymenophyllum","Crepidomanes","Vandenboschia","Didymoglossum","Abrodictyum","Trichomanes","Cephalomanes","Callistopteris"])
    taxa=T.index.to_numpy()[J]
    rows=[];detail=[]
    for sub,k in [("all",np.ones(len(J),bool)),("Hymenophyllum",h),("Hymenophyllaceae",family),("other_ferns",~family)]:
        if not k.any():continue
        wt=r.weights(J[k]);group=block[k]
        for name,x in pred.items():
            assert np.isfinite(x).all(),name
            d=x[k]-pred["weather"][k];v=x[k]-pred[name.replace("actual","shuffle")][k]
            lo,hi=r.bootstrap(d,group,wt);sl,sh=r.bootstrap(v,group,wt)
            rows.append(dict(scale=scale,mode=mode,subset=sub,arm=name,sets=int(k.sum()),taxa=len(set(J[k])),blocks=len(set(group)),nll=wt@x[k],delta_weather=wt@d,lo=lo,hi=hi,delta_shuffle=wt@v,shuffle_lo=sl,shuffle_hi=sh))
        if sub=="Hymenophyllum":
            for taxon in sorted(set(taxa[k])):
                ix=k&(taxa==taxon)
                for name,x in pred.items():detail.append(dict(scale=scale,taxon=taxon,arm=name,sets=int(ix.sum()),nll=x[ix].mean(),delta_weather=(x[ix]-pred["weather"][ix]).mean()))
    return rows,detail
def region_choices(P,D,G,T,Jold):
    M=P.merge(D[["pixel","k","block"]],on="pixel",validate="m:1")
    effort=M.groupby("k").agg(records=("key","size"),species=("taxon","nunique"))
    pos=M[["taxon","k"]].drop_duplicates()
    good=effort[(effort.records>=5)&(effort.species>=2)].index
    block=G.set_index("k").block;index={k:i for i,k in enumerate(G.k)}
    I=[];J=[]
    for j in np.unique(Jold):
        t=T.index[j];pk=pos[pos.taxon==t].k.to_numpy()
        positive=set(pk)
        for k in sorted(positive&set(good)):
            e=effort.loc[k,"records"];p=[x for x in good if x not in positive and block[x]==block[k] and .25<=effort.loc[x,"records"]/e<=4]
            if len(p)>=3:I.append([index[k],*[index[x] for x in rng.choice(p,3,replace=False)]]);J.append(j)
    return np.array(I,dtype=int).reshape(-1,4),np.array(J,dtype=int)
def basefit(G,I,J,T,tr,C):
    train=np.unique(I[tr]);sc=StandardScaler().fit(G.iloc[train][C]);c=centered(sc.transform(G[C]).astype(np.float32),I)
    v=T[r.TRAITS].to_numpy()[J].astype(np.float32)
    B=np.concatenate([c,(c[:,:,:,None]*v[:,None,None,:]).reshape(len(I),4,-1)],axis=2)
    wt=r.weights(J[tr]);coef=r.fit(B[tr],wt);return B@coef,wt,train
def transfer(F,T,I,J,U,V):
    # Only atlas outcomes in training; new occurrence outcome evaluated once
    # on held-out atlas geographic block AND genus.
    G=F["combined"];n=len(I);oldb=G.block.to_numpy()[I[:,0]];oldg=labels(T,J)
    newb=G.block.to_numpy()[U[:,0]];newg=labels(T,V)
    if len(U)<1 or len(set(G.block.to_numpy()[U[:,0]]))<3:return [],[]
    keep=np.isin(newb,oldb)&np.isin(newg,oldg);U=U[keep];V=V[keep];newb=newb[keep];newg=newg[keep]
    if not len(U):return [],[]
    X=np.concatenate([I,U]);K=np.r_[J,V];filmy=T.filmy.to_numpy()[K]
    reg=r.folds(oldb);tax=r.folds(oldg)
    names=["static","weather","actual_dry","shuffle_dry","actual_full","shuffle_full"]
    pred={a:np.full(len(U),np.nan) for a in names}
    for _,rb in reg:
      for _,gt in tax:
        B=set(oldb[rb]);H=set(oldg[gt])
        tr=np.flatnonzero(~np.isin(oldb,list(B))&~np.isin(oldg,list(H)))
        te=np.flatnonzero(np.isin(newb,list(B))&np.isin(newg,list(H)))
        if not len(te):continue
        b,wt,train=basefit(G,X,K,T,tr,C)
        w=centered(residual(F,train,C,W)["combined"],X);coef=fit_offset(w[tr],b[tr],wt);a=b+w@coef
        off={"static":b,"weather":a}
        for typ in ["actual","shuffle"]:
            y=[f"{typ}_drygain",f"{typ}_lightgain",f"{typ}_drygain_tail",f"{typ}_lightgain_tail"]
            z=centered(residual(F,train,C+W,y)["combined"],X);z=np.concatenate([z,z[:,:,:2]*filmy[:,None,None]],axis=2)
            for name,ix in [("dry",[0,2,4]),("full",[0,1,2,3,4,5])]:
                zz=z[:,:,ix];co=fit_offset(zz[tr],a[tr],wt);off[typ+"_"+name]=a+zz@co
        for name,u in off.items():
            q=u[n+te];pred[name][te]=logsumexp(q,axis=1)-q[:,0]
        print("RF41 regional external fold",len(tr),len(te),flush=True)
    return evaluate_scores(pred,T,V,newb,"joint_atlas_training","20km")
def local_choices(P,D,T):
    P=P.merge(D[["pixel","k","block","z"]],on="pixel",validate="m:1")
    # Exact target group background from same 20km cell and recording year;
    # 250m elevation caliper, no focal species recorded at control in any year.
    index={p:i for i,p in enumerate(D.pixel)}
    pool={a:v[["pixel","z"]].drop_duplicates().to_numpy() for a,v in P.groupby(["k","year"])}
    C=P[P.in_atlas_panel==True].sort_values("year").drop_duplicates(["taxon","pixel"])
    I=[];J=[]
    for t,v in C.groupby("taxon"):
        if t not in T.index:continue
        pos=set(v.pixel)
        for row in v.itertuples():
            a=pool[(row.k,row.year)];cand=a[(~np.isin(a[:,0],list(pos)))&(abs(a[:,1]-row.z)<=250),0].astype(int)
            if len(cand)>=3:I.append([index[row.pixel],*[index[x] for x in rng.choice(cand,3,replace=False)]]);J.append(T.index.get_loc(t))
    I=np.array(I,dtype=int).reshape(-1,4);J=np.array(J,int)
    if len(I):
        B=D.block.to_numpy()[I[:,0]];ok=[]
        for j in np.unique(J):
            m=J==j
            if m.sum()>=5 and len(set(B[m]))>=3:ok.append(j)
        keep=np.isin(J,ok);I=I[keep];J=J[keep]
    return I,J
def local(P,D,T):
    if P.empty or D.empty:return [],[],dict(local_sets=0)
    S=pd.read_csv("continuous/stratum_metrics.csv").groupby("site",as_index=False).mean(numeric_only=True)
    for typ in ["actual","shuffle"]:S[typ+"_drygain"]=S.rain_dry48-S[typ+"_dry48"]
    D=D.merge(S[["site",*W,"actual_drygain","shuffle_drygain"]],on="site",validate="m:1")
    D["survey_log"]=np.log1p(D.pixel.map(P.groupby("pixel").size()))
    C0=["z","north1","east1","tpi2","tpi5","relief","sea","tas_jja","pr_jja","d_modis","annual","warm_minus_cold","dry_annual","warm_night_minus_day","survey_log"]
    D=D.dropna(subset=C0+W+["actual_drygain","shuffle_drygain"]).reset_index(drop=True);P=P[P.pixel.isin(D.pixel)]
    I,J=local_choices(P,D,T)
    if not len(I):return [],[],dict(local_sets=0)
    block=D.block.to_numpy()[I[:,0]];gen=labels(T,J)
    cross=np.ptp(D.stratum.to_numpy()[I],axis=1)>0
    coverage=dict(local_sets=len(I),local_taxa=len(set(J)),local_regions=len(set(block)),local_genera=len(set(gen)),hym_sets=int((gen=="Hymenophyllum").sum()),cross_strata_sets=int(cross.sum()),hym_cross_strata_sets=int((cross&(gen=="Hymenophyllum")).sum()))
    if len(set(block))<5 or len(set(gen))<5:return [],[],coverage
    F={"combined":D};filmy=T.filmy.to_numpy()[J]
    reg=r.folds(block);tax=r.folds(gen);names=["static","weather","actual_dry","shuffle_dry"]
    pred={k:np.full(len(I),np.nan) for k in names}
    for _,rb in reg:
        for _,gt in tax:
            a=np.isin(block,block[rb]);b=np.isin(gen,gen[gt]);tr=np.flatnonzero(~a&~b);te=np.flatnonzero(a&b)
            if not len(te):continue
            bas,wt,train=basefit(D,I,J,T,tr,C0);w=centered(residual(F,train,C0,W)["combined"],I);m=fit_offset(w[tr],bas[tr],wt);w=bas+w@m
            off={"static":bas,"weather":w}
            for typ in ["actual","shuffle"]:
                z=centered(residual(F,train,C0+W,[typ+"_drygain"])["combined"],I);z=np.concatenate([z,z*filmy[:,None,None]],axis=2);co=fit_offset(z[tr],w[tr],wt);off[typ+"_dry"]=w+z@co
            for name,u in off.items():pred[name][te]=logsumexp(u[te],axis=1)-u[te,0]
            print("RF41 local joint fold",len(tr),len(te),flush=True)
    a,b=evaluate_scores(pred,T,J,block,"joint_new_record_training","within20km")
    if cross.any():
        c,d=evaluate_scores({k:v[cross] for k,v in pred.items()},T,J[cross],block[cross],"joint_new_record_training","within20km_crossstrata");a+=c;b+=d
    return a,b,coverage
def main():
    F=make_features();G=F["combined"];T=pd.read_csv("prep/traits.csv",index_col=0);q=np.load("prep/choices.npz");I=q["I"];J=q["J"]
    P=pd.read_csv("point_records.csv");D=pd.read_csv("point_covariates.csv")
    U,V=region_choices(P,D,G,T,J)
    a,b=transfer(F,T,I,J,U,V)
    c,d,coverage=local(P,D,T);a+=c;b+=d
    pd.DataFrame(a,columns=["scale","mode","subset","arm","sets","taxa","blocks","nll","delta_weather","lo","hi","delta_shuffle","shuffle_lo","shuffle_hi"]).to_csv(O/"scores.csv",index=False)
    pd.DataFrame(b).to_csv(O/"hymenophyllum_species_scores.csv",index=False)
    (O/"decision.json").write_text(json.dumps(dict(product_modified=False,regional_choices=len(U),regional_taxa=len(set(V)),regional_hym_sets=int((labels(T,V)=="Hymenophyllum").sum()),**coverage,limits="Recent 2023-26 all-source GBIF human-observation panel, taxon/pixel/year deduplicated; source quality may vary, not actual absence; region/genus held-out atlas fit transferred to independent contemporary records; local independent analysis at 500m pixels but dynamic weather is shared across 3 altitude bands, not 500m meteorology. No true physiology or fog observations inferred. Controls target-group sightings, same 20km/year and 250m elevation; observation biases remain."),indent=2))
    print((O/"decision.json").read_text(),flush=True)
if __name__=="__main__":main()
