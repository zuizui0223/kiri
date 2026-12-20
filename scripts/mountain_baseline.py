"""Leave-one-site-out scores of calibrated MCI and references on the step-0 truth panels.

Run inside the frozen MCI checkout (PYTHONPATH=frozen) so point_layers is the frozen code.
Outputs carry no coordinates.
"""
from __future__ import annotations

import argparse
import glob
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

EPS = 1e-4


def logit(p):
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def expit(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, float)))


def design(df: pd.DataFrame, model: str, groups: list[str]) -> np.ndarray:
    cols = [np.ones(len(df))]
    if model == "elev_only":
        cols.append(df.elev.to_numpy(float) / 1000.0)
    elif model == "mci_cal":
        cols.append(logit(df.mci.to_numpy(float)))
    for g in groups[1:]:
        cols.append((df.group == g).to_numpy(float))
    return np.column_stack(cols)


def loo(df: pd.DataFrame, model: str) -> np.ndarray:
    """Leave-one-site-out predictions of the target fraction."""
    if model == "mci_raw":
        return df.mci.to_numpy(float)
    groups = sorted(df.group.unique())
    y = logit(df.y.to_numpy(float))
    pred = np.full(len(df), np.nan)
    for i in range(len(df)):
        tr = np.arange(len(df)) != i
        X = design(df, model, groups)
        Xt, yt = X[tr], y[tr]
        keep = Xt.any(0) | (np.arange(X.shape[1]) == 0)   # drop group columns absent from training
        beta, *_ = np.linalg.lstsq(Xt[:, keep], yt, rcond=None)
        pred[i] = expit(X[i, keep] @ beta)
    return pred


def score(df: pd.DataFrame, models: list[str], unit: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    sites = df.copy()
    for m in models:
        p = loo(df, m)
        sites[f"pred_{m}"] = p
        err = np.abs(p - df.y.to_numpy(float)) * unit
        c = df.contact.to_numpy(bool)
        rho = pd.Series(p).corr(pd.Series(df.y.to_numpy(float)), method="spearman")
        rows.append(dict(model=m, n=len(df), n_contact=int(c.sum()),
                         mae_contact=float(err[c].mean()) if c.any() else np.nan,
                         mae_all=float(err.mean()), mae_basin=float(err[~c].mean()) if (~c).any() else np.nan,
                         spearman_all=float(rho)))
    return pd.DataFrame(rows), sites


def load_panels(inv: Path) -> dict[str, pd.DataFrame]:
    rel = pd.read_csv(inv / "relief.csv", dtype={"key": str})
    jst = pd.read_csv(inv / "jma/jma_stations.csv")
    jin = pd.read_csv(inv / "summary/jma_inventory.csv")
    a = jin[jin.usable].merge(jst[["block_no", "lat", "lon"]], on="block_no")
    a = a.assign(site=a.block_no.astype(str), group="JP", y=a.fog_days_mean / 365.0)

    ist = pd.read_csv(inv / "isd/isd_stations.csv", dtype={"sid": str})
    iin = pd.read_csv(inv / "summary/isd_inventory.csv", dtype={"sid": str})
    cst = pd.read_csv(inv / "codis/codis_stations.csv", dtype={"sid": str})
    cin = pd.read_csv(inv / "summary/codis_inventory.csv", dtype={"sid": str})
    jp = iin.merge(ist[["sid", "lat", "lon"]], on="sid").assign(group="JP")
    tw = cin.merge(cst[["sid", "lat", "lon"]], on="sid").assign(group="TW")
    b = pd.concat([jp[jp.usable_vis_a1], tw[tw.usable]], ignore_index=True)
    b = b.assign(site=b.sid, y=b.fog_pct / 100.0)
    c = pd.concat([jp[jp.usable_rh], tw[tw.usable]], ignore_index=True)
    c = c.assign(site=c.sid, y=c.rh98_pct / 100.0)
    out = {}
    for k, d in (("A_fog_days_1991_2020", a), ("B_hourly_fog_2016_2024", b), ("C_rh98_2016_2024", c)):
        d = d.dropna(subset=["y", "lat", "lon", "elev"]).copy()
        d["contact"] = (d.rise5 >= 300).fillna(False).astype(bool)   # same rule as step 0
        out[k] = d[["site", "name", "group", "lat", "lon", "elev", "rise5", "contact", "y"]].reset_index(drop=True)
    return out


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--acc", type=Path, default=Path("acc"))
    p.add_argument("--inv", type=Path, default=Path("inv"))
    p.add_argument("--out", type=Path, default=Path("res"))
    a = p.parse_args(argv)
    from scripts.mci_pilot import load_climatology, point_layers   # frozen code via PYTHONPATH

    for f in glob.glob(str(a.acc / "**/*.npz"), recursive=True):
        f = Path(f)
        if f.parent != a.acc:
            shutil.move(str(f), a.acc / f.name)
    clim = load_climatology(str(a.acc))
    a.out.mkdir(parents=True, exist_ok=True)
    panels = load_panels(a.inv)
    lines = ["# Calibrated MCI baseline on mountain truth panels (leave one site out)", "",
             "Frozen MCI (code 0ece1c6, accumulation run 49945854061), annual cif at reported station height. "
             "Calibration logit(y) = a + b·logit(MCI) (+ country intercept where both JP and TW occur). "
             "Primary metric: absolute error at contact sites (≥ 300 m above the 5 km GLO-90 minimum). "
             "Units: panel A days per year, panels B and C percentage points.", ""]
    allscores = []
    for name, d in panels.items():
        v = point_layers(clim, d.lon.to_numpy(float), d.lat.to_numpy(float), d.elev.to_numpy(float))
        d["mci"] = np.asarray(v["cif_annual"], float)
        d["below_share"] = np.asarray(v["below_lowest_level_share"], float)
        d = d[np.isfinite(d.mci)].reset_index(drop=True)
        unit = 365.0 if name.startswith("A") else 100.0
        models = ["null", "elev_only", "mci_cal"] + ([] if name.startswith("A") else ["mci_raw"])
        s, sites = score(d, models, unit)
        s.insert(0, "panel", name)
        allscores.append(s)
        sites.drop(columns=["lat", "lon"]).to_csv(a.out / f"{name}_sites.csv", index=False)
        lines += [f"## {name}", "", f"Sites {len(d)}, contact {int(d.contact.sum())}, "
                  f"median lowest-level substitution share {np.nanmedian(d.below_share):.2f}", "",
                  "|Model|MAE contact|MAE all|MAE basin|Spearman all|", "|---|---:|---:|---:|---:|"]
        lines += [f"|{r.model}|{r.mae_contact:.2f}|{r.mae_all:.2f}|{r.mae_basin:.2f}|{r.spearman_all:.2f}|"
                  for r in s.itertuples()]
        lines += ["", "|Site|Name|Group|Elev m|Contact|Observed|MCI raw|" + "|".join(models) + "|",
                  "|---|---|---|---:|---|---:|---:|" + "---:|" * len(models)]
        for r in sites.sort_values("y", ascending=False).itertuples():
            vals = "|".join(f"{getattr(r, 'pred_' + m) * unit:.1f}" if unit == 365.0 else f"{getattr(r, 'pred_' + m) * unit:.2f}" for m in models)
            lines.append(f"|{r.site}|{r.name}|{r.group}|{r.elev:.0f}|{'yes' if r.contact else ''}|"
                         f"{r.y * unit:.2f}|{r.mci * 100:.2f}%|{vals}|")
        lines.append("")
    pd.concat(allscores).to_csv(a.out / "scores.csv", index=False)
    (a.out / "README.md").write_text("\n".join(lines))
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
