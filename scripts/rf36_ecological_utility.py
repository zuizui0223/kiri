"""RF36: independent ecological utility of fixed RealFog Japan v1.2.
No plant observations are used to adjust fog values or as meteorological labels.
Conditional maximum-entropy choice is a one-step inverse-preference model, NOT
trajectory IRL. Other taxon records are sampling controls, not proven absences.
Outputs are aggregate only (no exact locations or occurrence identifiers).
"""
import hashlib,json,glob,sys
from pathlib import Path
import numpy as np,pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from pyproj import Transformer

O=Path("rf36");O.mkdir(exist_ok=True)
P=Path("rf36-input")
GEO=["z","z2","north1","east1","north5","east5","tpi2","tpi5","tpi10","relief","sea"]
CLI=["tas_jja","tas_djf","pr_jja","pr_djf"]
CLOUD=["d_warm","d_warm_0800","d_warm_1500","d_modis"]
BASE=GEO+CLI
FOG=["f11_annual","f12_annual","f12_warm","f12_cold","f12_diel_warm","f12_norain_annual","f12_norain_warm"]
ARMS={"elevation":["z","z2"],"climate_terrain":BASE,"climate_slopecloud":BASE+CLOUD,
      "climate_rf11":BASE+["f11_annual"],"climate_rf12":BASE+["f12_annual"],
      "climate_rf12_season":BASE+["f12_warm","f12_cold"],
      "climate_rf12_diel":BASE+["f12_warm","f12_cold","f12_diel_warm"],
      "climate_rf12_dry":BASE+["f12_norain_annual","f12_norain_warm"],
      "climate_slopecloud_rf12":BASE+CLOUD+["f12_annual"],
      "climate_slopecloud_rf12_diel":BASE+CLOUD+["f12_warm","f12_cold","f12_diel_warm"]}
ALL=sorted(set(sum(ARMS.values(),[])))
HYMENO=2372;FERN=7228684
RNG=np.random.default_rng(20261231)
def one(p):
    a=glob.glob(p,recursive=True);assert len(a)==1,(p,a);return a[0]
def sha(p):
    with open(p,"rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def join_layers(d):
    L=np.load(P/"p2-layers/layers.npz")
    keys=L["i"].astype("int64")*5000+L["j"].astype("int64")
    idx=pd.Series(np.arange(len(keys)),index=keys);assert idx.index.is_unique
    i=np.floor((46-d.lat)/.005).astype(int);j=np.floor((d.lon-122)/.005).astype(int)
    d=d.assign(gridkey=i*5000+j)
    ix=d.gridkey.map(idx);d=d[ix.notna()].copy();ix=ix[ix.notna()].astype(int)
    for k in GEO+CLI+CLOUD:
        if k!="z2":d[k]=L[k][ix]
    d["z2"]=(d.z/1000)**2
    d=d[d.z>=600].copy()
    x,y=Transformer.from_crs("EPSG:4326","EPSG:6933",always_xy=True).transform(d.lon.to_numpy(),d.lat.to_numpy())
    for scale in (50,100):
        d["b"+str(scale)]=[f"{a}:{b}" for a,b in zip(np.floor(x/(scale*1000)).astype(int),np.floor(y/(scale*1000)).astype(int))]
    d["x"]=x;d["y"]=y;d["band"]=(d.z//100).astype(int)
    return d

def raster_sample(d,pattern,bands,scale=.0001):
    import rasterio as rio
    with rio.open(one(pattern)) as f:
        row,col=map(np.asarray,rio.transform.rowcol(f.transform,d.lon,d.lat))
        keep=(row>=0)&(row<f.height)&(col>=0)&(col<f.width)
        x=np.full((len(d),len(bands)),np.nan)
        for k,b in enumerate(bands):
            a=f.read(b);v=a[row[keep],col[keep]].astype(float)
            if f.nodata is not None:v[v==f.nodata]=np.nan
            if scale!=1:v[v>10000]=np.nan
            else:v[v==0]=np.nan
            x[keep,k]=v*scale
        return x

def exposure(d):
    d=d.copy()
    d["f11_annual"]=raster_sample(d,"v11/**/*_fog.tif",[3])[:,0]
    d[["f12_warm","f12_cold","f12_annual"]]=raster_sample(d,"v12/**/*_fog.tif",[1,2,3])
    d["method"]=raster_sample(d,"v12/**/*_method.tif",[1],1.)[:,0]
    d[["f12_norain_warm","f12_norain_annual"]]=raster_sample(d,"v12/**/*_fog_without_rain.tif",[1,3])
    H=raster_sample(d,"v12/**/*_fog_by_hour_may-oct.tif",list(range(1,9)))
    d["f12_diel_warm"]=H[:,[0,1,7]].mean(1)-H[:,[3,4,5]].mean(1)
    v=d.method==1
    assert np.allclose(d.loc[v,"f11_annual"],d.loc[v,"f12_annual"],equal_nan=True)
    return d

def panels():
    records=pd.read_csv(P/"p2-records/records.csv")
    a=records[records.cls==FERN].copy()
    a["g"]=(a.family==HYMENO).astype(int);a["pair"]="fern";a["species"]=a.sp
    a=exposure(join_layers(a))
    bry=records[records.grp.isin(["moss","liverwort"])].copy()
    bry["g"]=(bry.grp=="liverwort").astype(int);bry["species"]=bry.sp
    bry=exposure(join_layers(bry))
    b=pd.read_csv(P/"fog-records/records.csv")
    b=exposure(join_layers(b))
    # Coordinate precision is primary. Label-elevation agreement also admits
    # unreported uncertainty but cannot establish horizontal precision.
    quality=(b.unc<=1000)|((b.elev-b.z).abs()<=100)&(b.unc.fillna(1000)<=1000)
    return {"p2_fern_le1000":a[a.unc<=1000],"p2_fern_le500":a[a.unc<=500], "p2_liverwort_vs_moss_exploratory":bry,
            "fogtaxa_fern_quality":b[(b.pair=="fern")&quality],
            "fogtaxa_fern_all":b[b.pair=="fern"],
            "fogtaxa_lichen_quality":b[(b.pair=="lichen")&quality],
            "fogtaxa_lichen_all":b[b.pair=="lichen"]}
def canonical(d):
    # One target/control record per 500m cell, prefer best stated accuracy.
    d=d.dropna(subset=ALL+["method"]).copy()
    d=d.sort_values(["unc","key"],na_position="last").drop_duplicates(["g","gridkey"]).reset_index(drop=True)
    return d

def folds(d):
    ng=d.groupby("g").b100.nunique()
    if len(ng)<2 or ng.min()<3:return []
    cv=StratifiedGroupKFold(min(5,int(ng.min())),shuffle=True,random_state=36)
    out=[]
    for k,(tr,te) in enumerate(cv.split(d,d.g,d.b100)):
        if d.iloc[tr].g.nunique()<2:continue
        assert not set(d.iloc[tr].b100)&set(d.iloc[te].b100)
        out.append((k,tr,te))
    return out

def balanced_nll(y,p):
    p=np.clip(p,1e-8,1-1e-8);loss=-(y*np.log(p)+(1-y)*np.log1p(-p))
    return float(np.mean([loss[y==i].mean() for i in [0,1]])) if len(np.unique(y))==2 else np.nan

def paired_delta(a,b,group,y=None,seed=9):
    # Positive means added features are worse. Resample whole 100km blocks.
    G=pd.DataFrame({"group":group,"d":np.asarray(a)-np.asarray(b)})
    if y is not None:G["y"]=y
    rng=np.random.default_rng(seed)
    blocks=np.unique(G.group);nb=len(blocks)
    if nb<3:return [np.nan,np.nan]
    if y is None:
        z=G.groupby("group").d.agg(["sum","count"]).reindex(blocks).to_numpy()
        ix=rng.integers(0,nb,(2000,nb));s=z[ix].sum(1);v=s[:,0]/s[:,1]
    else:
        z=G.groupby(["group","y"]).d.agg(["sum","count"]).reindex(pd.MultiIndex.from_product([blocks,[0,1]]),fill_value=0).to_numpy().reshape(nb,2,2)
        ix=rng.integers(0,nb,(2000,nb));s=z[ix].sum(1);v=np.full(len(s),np.nan);ok=(s[:,:,1]>0).all(1);v[ok]=(s[ok,:,0]/s[ok,:,1]).mean(1)
    return np.nanquantile(v,[.025,.975]).tolist()
def group_score(d,fs):
    y=d.g.to_numpy(int);pred={m:np.full(len(d),np.nan) for m in ARMS};co=[]
    for fold,tr,te in fs:
        for m,cols in ARMS.items():
            X=d[cols].to_numpy(float);sc=StandardScaler().fit(X[tr])
            model=LogisticRegression(C=.1,class_weight="balanced",max_iter=2000).fit(sc.transform(X[tr]),y[tr])
            pred[m][te]=model.predict_proba(sc.transform(X[te]))[:,1]
            co.extend(dict(arm=m,feature=c,fold=fold,coef=float(v)) for c,v in zip(cols,model.coef_[0]))
    ok=np.isfinite(pred["climate_terrain"])
    if ok.sum()==0:return [],co
    y=y[ok];g=d.b100.to_numpy()[ok];out=[]
    loss=lambda p: -(y*np.log(np.clip(p,1e-8,1-1e-8))+(1-y)*np.log1p(-np.clip(p,1e-8,1-1e-8)))
    for m in ARMS:
        p=pred[m][ok];ref=pred["climate_terrain"][ok]
        l=loss(p);r=loss(ref);lo,hi=paired_delta(l,r,g,y)
        out.append(dict(arm=m,n=len(y),positives=int(y.sum()),blocks=len(set(g)),
            auc=roc_auc_score(y,p) if len(set(y))==2 else np.nan,balanced_logloss=balanced_nll(y,p),
            delta_logloss=balanced_nll(y,p)-balanced_nll(y,ref),delta_lo=lo,delta_hi=hi))
    return out,co

def choice_sets(d,match_dataset=False):
    # Observed filmy fern cell plus up to 4 distinct other-fern cells in
    # exactly the same 50km block and 100m elevation bin; no false absences.
    # For co-recorded cells, omit those cells as controls.
    rng=np.random.default_rng(36)
    keys=["b50","band"]+(["dataset"] if match_dataset else [])
    res=[]
    for _,q in d.groupby(keys,dropna=False,sort=True):
        a=q[q.g==1];b=q[(q.g==0)&~q.gridkey.isin(a.gridkey)]
        # The 50km and 100km grids share a common origin; every choice is
        # contained in one 100km fold block.
        for t in a.itertuples():
            v=b[b.b100==t.b100]
            if len(v)==0:continue
            k=min(4,len(v));control=rng.choice(v.index.to_numpy(),size=k,replace=False)
            res.append((int(t.Index),np.r_[int(t.Index),control]))
    return res

def choice_score(d,fs,match_dataset=False):
    S=choice_sets(d,match_dataset)
    if len(S)<10:return [],[]
    n=len(S);ids=np.zeros((n,5),int);mask=np.zeros((n,5),bool)
    for i,(a,b) in enumerate(S):ids[i,:len(b)]=b;mask[i,:len(b)]=True
    groups=d.b100.to_numpy()[ids[:,0]];assert np.all((d.b100.to_numpy()[ids]==groups[:,None])|~mask)
    pred={m:np.full(n,np.nan) for m in ARMS};top={m:np.full(n,np.nan) for m in ARMS};pair={m:np.full(n,np.nan) for m in ARMS}
    co=[]
    for fold,tr,te in fs:
        train=np.isin(ids[:,0],tr);test=np.isin(ids[:,0],te)
        if train.sum()<5 or test.sum()==0:continue
        assert np.isin(ids[train][mask[train]],tr).all() and np.isin(ids[test][mask[test]],te).all()
        for m,cols in ARMS.items():
            X=StandardScaler().fit(d.iloc[tr][cols]).transform(d[cols]);A=X[ids]
            A=A-A[:,[0],:] # only relative reward is identifiable
            B=A[train];M=mask[train]
            def objective(w):
                u=np.einsum("ijk,k->ij",B,w);u=np.where(M,u,-np.inf)
                logz=logsumexp(u,axis=1);p=np.exp(u-logz[:,None])
                # Fixed regularization chosen before scoring external folds.
                return float(logz.mean()+.05*(w@w)),np.einsum("ij,ijk->k",p,B)/len(B)+.1*w
            opt=minimize(objective,np.zeros(len(cols)),jac=True,method="L-BFGS-B")
            assert opt.success,opt.message
            co.extend(dict(arm=m,feature=c,fold=fold,reward=float(v)) for c,v in zip(cols,opt.x))
            u=np.einsum("ijk,k->ij",A[test],opt.x);M=mask[test]
            pred[m][test]=logsumexp(np.where(M,u,-np.inf),axis=1)
            rank=(np.sum((u[:,1:]<0)&M[:,1:],axis=1)+.5*np.sum((u[:,1:]==0)&M[:,1:],axis=1))/(M.sum(1)-1)
            pair[m][test]=rank;top[m][test]=(rank==1)
    ok=np.isfinite(pred["climate_terrain"])
    if ok.sum()==0:return [],co
    out=[]
    for m in ARMS:
        a,b=pred[m][ok],pred["climate_terrain"][ok];lo,hi=paired_delta(a,b,groups[ok])
        out.append(dict(arm=m,sets=int(ok.sum()),blocks=len(set(groups[ok])),mean_options=float(mask[ok].sum(1).mean()),
            nll=float(a.mean()),pairwise_rank=float(pair[m][ok].mean()),top1=float(top[m][ok].mean()),
            delta_nll=float((a-b).mean()),delta_lo=lo,delta_hi=hi))
    return out,co
def main():
    # Exact published archives; no raster is written or corrected using biology.
    assert sha("zip/realfog-japan-v1.2.zip")=="6bff476cf0d16eff5d2312497b961084c8ffe6738164bc3e07bd660fa804a5e9"
    assert sha("zip11/realfog-japan-v1.1.zip")=="c80c82c0ae5fe5fe61285431c4167044e4e9b666cab6f8d5e649405911075ebe"
    counts=[];scores=[];choices=[];co=[]
    for name,raw in panels().items():
        d=canonical(raw);fs=folds(d)
        counts.append(dict(panel=name,raw_mountain=len(raw),complete_cells=len(d),target=int(d.g.sum()),controls=int((1-d.g).sum()),species=d.species.nunique(),
            target_species=d.loc[d.g==1,"species"].nunique(),blocks=d.b100.nunique(),target_blocks=d.loc[d.g==1,"b100"].nunique(),
            corrected_cells=int((d.method!=1).sum()),corrected_target=int(((d.method!=1)&(d.g==1)).sum()),folds=len(fs)))
        if not fs or d.g.sum()<10:continue
        s,w=group_score(d,fs);scores += [dict(panel=name,**x) for x in s];co += [dict(panel=name,type="group_logit",**x) for x in w]
        for match in [False,True]:
            s,w=choice_score(d,fs,match);choices += [dict(panel=name,matched_dataset=match,**x) for x in s];co += [dict(panel=name,type="choice_same_dataset" if match else "choice",**x) for x in w]
        print(name,len(d),int(d.g.sum()),"blocks",d.b100.nunique(),flush=True)
    C=pd.DataFrame(counts);C.to_csv(O/"coverage.csv",index=False)
    S=pd.DataFrame(scores);S.to_csv(O/"group_scores.csv",index=False)
    Q=pd.DataFrame(choices);Q.to_csv(O/"choice_scores.csv",index=False)
    pd.DataFrame(co).to_csv(O/"coefficients_by_fold.csv",index=False)
    print(C.to_string(index=False),flush=True)
    print(S[S.arm.isin(["climate_terrain","climate_rf12","climate_rf12_diel","climate_slopecloud_rf12"])].round(4).to_string(index=False),flush=True)
    print(Q[(Q.matched_dataset==False)&Q.arm.isin(["climate_terrain","climate_rf12","climate_rf12_diel","climate_slopecloud_rf12"])].round(4).to_string(index=False),flush=True)
    (O/"decision.json").write_text(json.dumps({"product_modified":False,"observation_sources":{"p2":51756742815,"fogtaxa":51495987165},"model":"Ridge maxent (one-step conditional choice), not full trajectory IRL","heldout":"100-km spatial blocks; 50 km x 100 m matching for choice, additional data-source match","limitations":"Target-group versus target-group records, not absences or measured fog. Panels overlap and broad coordinates may be inaccurate; no causal or meteorological validation. Compare only common records."},indent=2))
if __name__=="__main__":main()
