"""Environment-first species screening; not a physiological adaptation test.

PO = relative chance of focal recording among target-group sampled cells.
PA = detection/recorded occurrence at genuinely surveyed cells.
No unvisited cells are called absences; no fog field is trained on biology.
"""
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

MIN_COVERAGE = .80
MIN_CLASS_TRAIN = 40
MIN_CLASS_BLOCK = 3
MIN_BLOCKS = 6
MIN_RESIDUAL_FOG_SD = .20
MIN_ABS_BETA = .10
KEYS = ["panel_id", "species_id", "mode"]
CELL = ["cell_id", "region", "block", "split", "fog", "coverage"]


def validate_cells(d, controls):
    if not controls or len(set(controls)) != len(controls):
        raise ValueError("nonempty unique baseline predictors required")
    if set(controls) & set(CELL + KEYS + ["y", "exposure_status"]):
        raise ValueError("baseline contains identifiers, outcome or fog")
    if not set(CELL + list(controls)).issubset(d):
        raise ValueError("missing cell metadata or covariates")
    if d[["cell_id", "region", "block", "split"]].isna().any().any():
        raise ValueError("missing cell identifiers")
    if not set(d.split).issubset({"discovery", "validation"}):
        raise ValueError("split must be frozen discovery/validation")
    for a, b in [("cell_id", "block"), ("cell_id", "region"),
                 ("block", "region"), ("region", "split")]:
        if (d.groupby(a)[b].nunique() > 1).any():
            raise ValueError("spatial split leakage: " + a + "/" + b)
    if ((d.coverage < 0) | (d.coverage > 1)).any():
        raise ValueError("coverage outside [0,1]")
    if (d.fog < 0).any():
        raise ValueError("negative fog exposure")
    for col in ["fog", "coverage"] + list(controls):
        if (d.groupby("cell_id")[col].nunique(dropna=False) > 1).any():
            raise ValueError("inconsistent cell covariate: " + col)


def usable_blocks(d):
    counts = d.groupby("block").y.agg(["sum", "count"])
    return counts.index[(counts["sum"] >= MIN_CLASS_BLOCK) &
                        (counts["count"] - counts["sum"] >= MIN_CLASS_BLOCK)]


def baseline(z):
    # Fixed modest nonlinear nuisance model; no response-driven tuning.
    return np.column_stack([z, z*z])


def fit_pair(d, controls):
    xcols = list(controls) + ["fog"]
    scale = StandardScaler().fit(d[xcols])
    z = scale.transform(d[xcols])
    x = baseline(z[:, :-1])
    blocks = pd.get_dummies(d.block, dtype=float).to_numpy()
    nuisance = np.column_stack([x, blocks])
    f = z[:, -1]
    resid = f - nuisance @ np.linalg.lstsq(nuisance, f, rcond=None)[0]
    residual_sd = float(np.std(resid))
    if residual_sd < MIN_RESIDUAL_FOG_SD:
        raise ValueError("fog_not_separable_from_baseline_and_block")
    y = d.y.to_numpy()
    m0 = LogisticRegression(C=1., max_iter=2000).fit(nuisance, y)
    m1 = LogisticRegression(C=1., max_iter=2000).fit(np.column_stack([x, f, blocks]), y)
    if max(m0.n_iter_.max(), m1.n_iter_.max()) >= 2000:
        raise ValueError("fit_nonconvergence")
    k = x.shape[1]
    beta = float(m1.coef_[0, k])

    def predict(other):
        znew = scale.transform(other[xcols])
        xx = baseline(znew[:, :-1])
        # Unseen block intercepts omitted. Within-block ranking is invariant to them.
        s0 = xx @ m0.coef_[0, :k]
        s1 = xx @ m1.coef_[0, :k] + beta * znew[:, -1]
        return s0, s1
    return beta, residual_sd, predict


def screen_one(d, controls, exposure_status, independent_blocks=False):
    r = {k: str(d[k].iloc[0]) for k in KEYS}
    r.update(exposure_status=exposure_status, n_input=len(d), status="blocked")
    if not set(d.y.unique()).issubset({0, 1}) or d.y.isna().any():
        raise ValueError("binary outcome required")
    if d.cell_id.duplicated().any():
        raise ValueError("duplicate species-cell within panel")
    if r["mode"] not in {"PA", "PO"}:
        raise ValueError("unknown mode")
    xcols = list(controls) + ["fog"]
    numeric = d[xcols + ["coverage"]].to_numpy(dtype=float)
    good = np.isfinite(numeric).all(axis=1) & (d.coverage >= MIN_COVERAGE)
    d = d.loc[good].copy()
    train = d[d.split == "discovery"].copy()
    test = d[d.split == "validation"].copy()
    r.update(n_usable=len(d), n_discovery=len(train), n_validation_before_overlap=len(test))
    if min(int(train.y.sum()), int(len(train)-train.y.sum())) < MIN_CLASS_TRAIN:
        return dict(r, reason="insufficient_discovery_classes")
    # Frozen covariate-range filter, independent of validation outcomes.
    lo, hi = train[xcols].min(), train[xcols].max()
    test = test.loc[((test[xcols] >= lo) & (test[xcols] <= hi)).all(axis=1)].copy()
    r["n_validation_overlap"] = len(test)
    r["validation_overlap_fraction"] = len(test) / max(1, r["n_validation_before_overlap"])
    if r["validation_overlap_fraction"] < .70:
        return dict(r, reason="insufficient_environmental_overlap")
    train = train[train.block.isin(usable_blocks(train))]
    test = test[test.block.isin(usable_blocks(test))]
    r.update(n_discovery_blocks=train.block.nunique(), n_validation_blocks=test.block.nunique(),
             n_discovery_regions=train.region.nunique(), n_validation_regions=test.region.nunique())
    if min(r["n_discovery_blocks"], r["n_validation_blocks"]) < MIN_BLOCKS:
        return dict(r, reason="insufficient_mixed_class_spatial_blocks")
    if min(int(train.y.sum()), int(len(train)-train.y.sum())) < MIN_CLASS_TRAIN:
        return dict(r, reason="insufficient_discovery_classes_after_block_filter")
    if min(int(test.y.sum()), int(len(test)-test.y.sum())) < MIN_CLASS_TRAIN:
        return dict(r, reason="insufficient_validation_classes")
    try:
        b0, sd0, pred = fit_pair(train, controls)
        b1, sd1, _ = fit_pair(test, controls)
    except ValueError as exc:
        if str(exc) in {"fog_not_separable_from_baseline_and_block", "fit_nonconvergence"}:
            return dict(r, reason=str(exc))
        raise
    s0, s1 = pred(test)
    t = test.assign(score0=s0, score1=s1)
    a0, a1 = [], []
    for _, g in t.groupby("block"):
        a0.append(roc_auc_score(g.y, g.score0))
        a1.append(roc_auc_score(g.y, g.score1))
    delta = np.asarray(a1)-np.asarray(a0)
    nplus = int((delta > 1e-12).sum())
    n = len(delta)
    direction = "positive" if min(b0,b1) >= MIN_ABS_BETA else (
        "negative" if max(b0,b1) <= -MIN_ABS_BETA else "unresolved")
    r.update(status="tested", reason="", beta_discovery=b0, beta_validation_refit=b1,
             residual_fog_sd_discovery=sd0, residual_fog_sd_validation=sd1,
             mean_auc_baseline=float(np.mean(a0)), mean_auc_fog=float(np.mean(a1)),
             mean_delta_auc=float(delta.mean()), median_delta_auc=float(np.median(delta)),
             blocks_improved=nplus, blocks_tested=n, direction=direction,
             p_block_sign=float(binomtest(nplus, n, .5, alternative="greater").pvalue)
             if independent_blocks else np.nan)
    r["replicated_directional_candidate"] = bool(direction != "unresolved" and
        nplus > n/2 and r["median_delta_auc"] > 0 and r["mean_delta_auc"] > 0)
    return r


def finalize(results, independent_blocks=False):
    """BY adjustment across the entire frozen attempted family, including blocks."""
    out = pd.DataFrame(results)
    if out.empty:
        raise ValueError("no species in frozen discovery family")
    out["q_by"] = np.nan
    out["multiplicity_confirmed"] = False
    if independent_blocks and "p_block_sign" in out:
        p = out.p_block_sign.fillna(1.).to_numpy()
        m = len(p)
        order = np.argsort(p)
        raw = p[order] * m * np.sum(1./np.arange(1,m+1)) / np.arange(1,m+1)
        adjusted = np.minimum(1., np.minimum.accumulate(raw[::-1])[::-1])
        q = np.empty(m); q[order] = adjusted
        valid = out.p_block_sign.notna()
        out.loc[valid, "q_by"] = q[valid.to_numpy()]
        candidates = out.get("replicated_directional_candidate", pd.Series(False,index=out.index)).eq(True)
        out["multiplicity_confirmed"] = (out.q_by <= .05) & candidates & (
            out.exposure_status == "validated") & (out["mode"] == "PA")
    return out


def screen_pa(panel, controls, exposure_status, independent_blocks=False):
    validate_cells(panel, controls)
    if not set(KEYS+["y"]).issubset(panel):
        raise ValueError("missing species outcome metadata")
    if panel[KEYS].isna().any().any() or not panel["mode"].eq("PA").all():
        raise ValueError("PA input requires identified, genuinely surveyed outcomes")
    return finalize([screen_one(g, controls, exposure_status, independent_blocks)
                     for _,g in panel.groupby(KEYS,sort=True)], independent_blocks)


def iter_po_panels(occurrences, cells, controls, min_discovery_cells=40):
    """A panel is a predeclared taxonomic group x comparable recording protocol.
    Input occurrences are normalized species-cell records, not a GBIF absence table.
    Discovery-only species eligibility; all recorded group cells are at-risk backgrounds.
    """
    validate_cells(cells, controls)
    if cells.cell_id.duplicated().any():
        raise ValueError("environment table must have unique cell IDs")
    cols = ["panel_id","species_id","cell_id"]
    if not set(cols).issubset(occurrences) or occurrences[cols].isna().any().any():
        raise ValueError("missing occurrence IDs")
    if not occurrences.cell_id.isin(cells.cell_id).all():
        raise ValueError("unjoined occurrence cells: audit missingness before screening")
    occ = occurrences[cols].drop_duplicates()
    for panel_id, group in occ.groupby("panel_id",sort=True):
        pool = cells[cells.cell_id.isin(group.cell_id)].copy()
        disc = pool.loc[pool.split.eq("discovery"),"cell_id"]
        n = group[group.cell_id.isin(disc)].groupby("species_id").cell_id.nunique()
        for species in n.index[n >= min_discovery_cells]:
            focal = group.loc[group.species_id.eq(species),"cell_id"]
            yield pool.assign(panel_id=panel_id,species_id=species,mode="PO",
                              y=pool.cell_id.isin(focal).astype(int))


def screen_po(occurrences, cells, controls, exposure_status, independent_blocks=False):
    return finalize([screen_one(d, controls, exposure_status, independent_blocks)
                     for d in iter_po_panels(occurrences,cells,controls)], independent_blocks)


def synthetic(seed=421):
    """Simulated software benchmark, never biological evidence."""
    rng = np.random.default_rng(seed)
    b = np.repeat(np.arange(24), 120)
    n = len(b)
    temp = rng.normal(size=n) + (b%6)*.3
    rain = rng.normal(size=n)
    fog = 1/(1+np.exp(-(.6*temp + .3*rain + rng.normal(size=n))))
    cells = pd.DataFrame(dict(cell_id=[str(i) for i in range(n)],
        region=["R"+str(i//4) for i in b],block=["B"+str(i) for i in b],
        split=np.where(b<12,"discovery","validation"),fog=fog,coverage=1.,
        temperature=temp,precipitation=rain))
    z = (fog-fog.mean())/fog.std()
    pa = []
    for name,beta in [("positive",1.8),("negative",-1.8),("null",0.)]:
        p = 1/(1+np.exp(-(-.4+.7*temp-.35*rain+.25*rain**2+beta*z)))
        y = rng.binomial(1,p)
        pa.append(cells.assign(species_id=name,panel_id="survey",mode="PA",y=y))
    # Simulated target-group pool; every cell has at least one other recorded species.
    oc = [cells[["cell_id"]].assign(species_id="background",panel_id="protocol")]
    for d in pa:
        oc.append(d.loc[d.y.eq(1),["cell_id","species_id"]].assign(panel_id="protocol"))
    return cells,pd.concat(pa,ignore_index=True),pd.concat(oc,ignore_index=True)
