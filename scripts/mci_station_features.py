"""Acquire real station-hour ERA5/DSM features for the MCI feasibility pilot.

This never exports calibrated 90 m climatologies. Station height comes from
station metadata; DSM height and discrepancy are separate audit variables.
"""
from __future__ import annotations
import argparse
import json
import pathlib
import time
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from kiri import mci
from kiri.mci_features import collocate_profiles, upslope_velocity


def terrain_point(z, lon, lat, west, south, sigma_m=500.):
    """500 m Gaussian smoothing, then metric east/north gradients at a point.

    A 3-sigma edge buffer plus one gradient pixel is unsupported; no invented neighbouring terrain.
    Slope is degrees; gradient is m/m. This is a fixed pilot scale, not a
    scale selected using held-out outcomes.
    """
    z = np.asarray(z, float)
    if z.ndim != 2 or z.shape[0] != z.shape[1]:
        raise ValueError("square one-degree terrain tile required")
    n = z.shape[0]
    row = int(np.floor((south + 1 - lat) * n))
    col = int(np.floor((lon - west) * n))
    if not (0 <= row < n and 0 <= col < n):
        raise ValueError("station outside supplied terrain tile")
    dy = 111320. / n
    dx = dy * np.cos(np.deg2rad(lat))
    if dx <= 0:
        raise ValueError("unsupported polar terrain")
    sy, sx = sigma_m / dy, sigma_m / dx
    by, bx = int(np.ceil(3 * sy)) + 1, int(np.ceil(3 * sx)) + 1
    result = dict(dsm_m=float(z[row, col]), terrain_supported=False,
                  dzdx_east=np.nan, dzdy_north=np.nan, terrain_slope=np.nan)
    if not (by <= row < n - by and bx <= col < n - bx):
        return result
    patch = z[row - by:row + by + 1, col - bx:col + bx + 1]
    if not np.isfinite(patch).all():
        return result
    smooth = gaussian_filter(patch, sigma=(sy, sx), mode="nearest", truncate=3.) if sigma_m > 0 else patch
    east = (smooth[by, bx + 1] - smooth[by, bx - 1]) / (2 * dx)
    north = -(smooth[by + 1, bx] - smooth[by - 1, bx]) / (2 * dy)
    result.update(terrain_supported=True, dzdx_east=float(east), dzdy_north=float(north),
                  terrain_slope=float(np.degrees(np.arctan(np.hypot(east, north)))))
    return result


def prepare_terrain(observations, out, cache):
    from scripts.mci_pilot import dem_tile
    from scripts.global_tile_pilot import urls
    out, cache = pathlib.Path(out), pathlib.Path(cache)
    out.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(observations, dtype={"station_id": str}, low_memory=False)
    names = ["station_id", "region", "latitude", "longitude", "elevation_m"]
    stations = d[names].drop_duplicates()
    if stations.station_id.duplicated().any():
        raise ValueError("station metadata changes; split or reconcile station versions before collocation")
    rows, ledger = [], []
    stations["west"] = np.floor(stations.longitude).astype(int)
    stations["south"] = np.floor(stations.latitude).astype(int)
    for (w, s), group in stations.groupby(["west", "south"], sort=True):
        rec = dict(west=int(w), south=int(s), source_url=urls(int(w), int(s))[0])
        path = cache / f"dem_{w}_{s}.npy"
        try:
            if path.exists():
                z = np.load(path, allow_pickle=False)
            else:
                z = dem_tile(int(w), int(s))
                if z is None:
                    raise ValueError("source terrain tile unavailable")
                np.save(path, z)
            for row in group.to_dict("records"):
                f = terrain_point(z, row["longitude"], row["latitude"], int(w), int(s))
                f["station_minus_dsm_m"] = float(row["elevation_m"] - f["dsm_m"])
                rows.append({**row, **f})
            rec["status"] = "ok"
        except Exception as exc:
            rec.update(status="failed", error=repr(exc))
            for row in group.to_dict("records"):
                rows.append({**row, "terrain_supported": False, "dsm_m": np.nan,
                             "dzdx_east": np.nan, "dzdy_north": np.nan,
                             "terrain_slope": np.nan, "station_minus_dsm_m": np.nan})
        ledger.append(rec)
        print(json.dumps(rec), flush=True)
    result = pd.DataFrame(rows)
    result["station_dsm_large_discrepancy"] = result.station_minus_dsm_m.abs() > 250
    result.to_csv(out / "terrain.csv", index=False)
    (out / "terrain_ledger.json").write_text(json.dumps(ledger, indent=2))
    meta = dict(status="actual_station_terrain_inventory", stations=len(result),
                terrain_supported=int(result.terrain_supported.sum()),
                smoothing_sigma_m=500, slope_units="degrees", gradient_units="metres/metre",
                height_reference="station metadata for atmospheric query; fixed GLO-90 DSM for terrain only",
                large_height_discrepancy_threshold_m=250,
                large_height_discrepancy_stations=result.loc[result.station_dsm_large_discrepancy, "station_id"].tolist(),
                unsupported_tiles=sum(r["status"] != "ok" for r in ledger))
    (out / "terrain_summary.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta), flush=True)


def prepare_panel(observations, terrain, years):
    d = pd.read_csv(observations, dtype={"station_id": str}, low_memory=False)
    d["time"] = pd.to_datetime(d.time, utc=True)
    d["slot"] = pd.to_datetime(d["slot"] if "slot" in d else d.time, utc=True)
    if d.duplicated(["station_id", "slot"]).any():
        raise ValueError("duplicate station-slot observation")
    schedule = mci.slots(years).tz_localize("UTC")
    d = d[d.slot.isin(schedule)].copy()
    tr = pd.read_csv(terrain, dtype={"station_id": str})
    fields = ["station_id", "dsm_m", "dzdx_east", "dzdy_north", "terrain_slope",
              "terrain_supported", "station_minus_dsm_m"]
    d = d.merge(tr[fields], on="station_id", how="left", validate="many_to_one")
    return d.sort_values(["slot", "station_id"]).reset_index(drop=True), schedule


def extract(observations, terrain, years, out, shard=0, nshards=1):
    from scripts.mci_era5 import Source, MODEL, SURFACE
    if not 0 <= shard < nshards:
        raise ValueError("invalid shard")
    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    d, schedule = prepare_panel(observations, terrain, years)
    plan = sorted(d.slot.unique())[shard::nshards]
    source = Source() if plan else None
    ledger, frames = [], []
    started = time.monotonic()
    try:
        for stamp in plan:
            q = d[d.slot == stamp].copy().reset_index(drop=True)
            ts = pd.Timestamp(stamp).tz_convert(None)
            rec = dict(slot=pd.Timestamp(stamp).isoformat(), observations=len(q), status="failed")
            t0 = time.monotonic()
            for attempt in range(2):
                try:
                    ids = np.unique(mci.bilinear_corners(q.longitude, q.latitude)[0])
                    f = source.fetch_features(ts, ids)
                    values = collocate_profiles(q.longitude, q.latitude, q.elevation_m, ids, **f)
                    for key, value in values.items():
                        q[key] = value
                    q["upslope_wind"] = upslope_velocity(q.u_at_height, q.v_at_height, q.dzdx_east, q.dzdy_north)
                    q["month"] = q.slot.dt.month
                    # Preserve the observation parser's nominal-slot day/night convention.
                    if "is_day" not in q:
                        q["is_day"] = [bool(mci.solar_elevation(t, x, y) > 0)
                                       for t, x, y in zip(q.slot, q.longitude, q.latitude)]
                    q["feature_time"] = q.slot
                    q["feature_shard"] = shard
                    frames.append(q)
                    rec.update(status="ok", profile_supported=int(q.profile_supported.sum()),
                               below_model_surface=int(q.below_model_surface.sum()),
                               precipitation_qc=source.last_precip_qc.copy())
                    break
                except Exception as exc:
                    rec["error"] = repr(exc)
                    if attempt == 0:
                        time.sleep(2)
            rec["seconds"] = time.monotonic() - t0
            ledger.append(rec)
            (out / f"ledger_{shard:02d}.json").write_text(json.dumps(ledger, indent=2))
            if len(ledger) % 8 == 0 or rec["status"] != "ok":
                print(json.dumps(rec), flush=True)
    finally:
        if source is not None:
            source.close()
    complete = len(ledger) == len(plan) and all(r["status"] == "ok" for r in ledger)
    result = pd.concat(frames, ignore_index=True) if frames else d.iloc[:0].copy()
    result.to_csv(out / f"features_{shard:02d}.csv.gz", index=False)
    summary = dict(status="complete" if complete else "incomplete", shard=shard, nshards=nshards,
                   years=list(years), scheduled_timestamps=len(schedule), observed_timestamps=len(d.slot.unique()),
                   planned=len(plan), successful=sum(r["status"] == "ok" for r in ledger),
                   rows=len(result), elapsed_seconds=time.monotonic() - started,
                   model_source=MODEL, surface_source=SURFACE, raw_cf_definition="model cloud fraction at station height",
                   terrain_sigma_m=500, terrain_slope_units="degrees", upslope_wind_units="m/s",
                   target_scope="ascertainable routine station reports; not canopy immersion truth or a climate normal")
    (out / f"summary_{shard:02d}.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary), flush=True)
    if not complete:
        raise RuntimeError("incomplete feature extraction; not eligible for calibration")


def combine(root, out, nshards):
    root, out = pathlib.Path(root), pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    frames, summaries = [], []
    for shard in range(nshards):
        meta = json.loads((root / f"summary_{shard:02d}.json").read_text())
        if meta["status"] != "complete" or meta["shard"] != shard or meta["nshards"] != nshards:
            raise ValueError("missing/incomplete/incompatible feature shard")
        if summaries and meta["years"] != summaries[0]["years"]:
            raise ValueError("mixed feature sampling years")
        q = pd.read_csv(root / f"features_{shard:02d}.csv.gz", dtype={"station_id": str})
        if len(q) != meta["rows"]:
            raise ValueError("feature row count differs from manifest")
        frames.append(q)
        summaries.append(meta)
    d = pd.concat(frames, ignore_index=True)
    if d.duplicated(["station_id", "slot"]).any():
        raise ValueError("overlapping feature shards")
    if not len(d):
        raise ValueError("no station-time features")
    d.sort_values(["slot", "station_id"]).to_csv(out / "panel.csv.gz", index=False)
    meta = dict(status="complete_feature_panel", rows=len(d), stations=int(d.station_id.nunique()),
                regions=sorted(d.region.unique()), profile_supported=int(d.profile_supported.sum()),
                unknown_labels=int(d.y.isna().sum()), shards=summaries,
                scope="paired sampled station reports only; not a 1991-2020 climatology")
    (out / "feature_summary.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps({k: v for k, v in meta.items() if k != "shards"}), flush=True)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="mode", required=True)
    p = sub.add_parser("terrain")
    p.add_argument("--observations", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--cache", default="data/mci_terrain")
    p = sub.add_parser("extract")
    p.add_argument("--observations", required=True)
    p.add_argument("--terrain", required=True)
    p.add_argument("--years", nargs="+", type=int, default=[1995, 2015])
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--nshards", type=int, default=1)
    p.add_argument("--out", required=True)
    p = sub.add_parser("combine")
    p.add_argument("--root", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--nshards", required=True, type=int)
    args = parser.parse_args()
    if args.mode == "terrain":
        prepare_terrain(args.observations, args.out, args.cache)
    elif args.mode == "extract":
        extract(args.observations, args.terrain, args.years, args.out, args.shard, args.nshards)
    else:
        combine(args.root, args.out, args.nshards)


if __name__ == "__main__":
    main()
