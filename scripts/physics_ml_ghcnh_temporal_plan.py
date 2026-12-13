"""V0.37: separately specified 2025 temporal transfer in prior spatial blocks.

This is not a replacement result for the failed V0.36 spatial-holdout gate.
Prior block exposure does not imply that every selected station was trained on.
No new 2025 observations or predictor values are read to select this panel.
"""
import argparse
import hashlib
import json
import pathlib
import shutil

import numpy as np
import pandas as pd

from scripts.fresh_global_calendar import blocks, zones, outside
from scripts.satellite_subgrid_audit import solar_regime
from scripts.physics_ml_ghcnh_report_bridge import aliases_for

YEAR = 2025
CAP = {2: 24, 1: 8, 0: 6}
RANK_SEED = "kiri-ml-v037-2025-temporal:"
INPUT_HASHES = {
    "crosswalk": "6df2f4567c85bb890697ab4bfe9da453b6c7430df4ef8b7cd92b58b74065c231",
    "metadata": "812ea50bd5efd1b9cc09d5800c55825b3d43b3c5aa75ab17b2848f43b1bfaaef",
    "history": "1994747ab4af1b97e63adb434b4d0d022f2daee76f0c144ea9ab46be2d906604",
    "pilot_plan": "bf884b98c09493b2d7a4a3c6079d642bf15a89b2cc304927185c957a163ef07d",
    "previous_plan": "8c70a012dcbc62aae3c6831efa57abb1f9a957ea88e320e9ac6a340f20dfd53f",
}


def sha256(raw):
    return hashlib.sha256(raw).hexdigest()


def schedule():
    return pd.DatetimeIndex([pd.Timestamp(year=2025, month=m, day=d, hour=h, tz="UTC")
        for m in range(1, 13) for d in (1, 8, 15, 22) for h in (0, 6, 12, 18)])


def eligible(crosswalk, prior_blocks, pilot_ids, pilot_ghcn_ids, pilot_blocks):
    h = crosswalk.copy()
    needed = {"id", "GHCN_ID", "LAT", "LON", "ELEV(M)", "metadata_matches",
              "nonunique_reverse_match", "year_file_present"}
    if not needed <= set(h):
        raise ValueError("frozen crosswalk schema")
    if h.id.duplicated().any():
        raise ValueError("duplicate legacy identity in frozen crosswalk")
    h["block"] = blocks(h.LON, h.LAT)
    h["zone"] = zones(h.LON, h.LAT)
    ok = h.metadata_matches.eq(1) & ~h.nonunique_reverse_match & h.year_file_present
    ok &= h.LAT.between(-90, 90) & h.LON.between(-180, 180) & h["ELEV(M)"].between(-100, 5000)
    ok &= np.isfinite(h[["LAT", "LON", "ELEV(M)"]].to_numpy(float)).all(axis=1)
    ok &= h.block.isin(prior_blocks) & outside(h.LON, h.LAT)
    h = h[ok].copy()
    if h.GHCN_ID.duplicated().any():
        raise ValueError("crosswalk contradicts one-to-one successor identity")
    before_pilot = len(h)
    h = h[~h.id.isin(pilot_ids) & ~h.GHCN_ID.isin(pilot_ghcn_ids) & ~h.block.isin(pilot_blocks)].copy()
    return h, before_pilot


def choose(h):
    q = h.copy()
    q["band"] = np.select([q["ELEV(M)"].ge(1500), q["ELEV(M)"].ge(500)], [2, 1], default=0)
    q["rank"] = q.id.map(lambda x: sha256((RANK_SEED + x).encode()))
    q = q.sort_values(["band", "rank"], ascending=[False, True]).drop_duplicates("block")
    q["cap"] = q.band.map(CAP)
    return q[q.groupby(["zone", "band"]).cumcount() < q.cap].copy()


def query_frame(plan):
    if plan["year"] != YEAR or not pd.DatetimeIndex(pd.to_datetime(plan["schedule"], utc=True)).equals(schedule()):
        raise ValueError("wrong frozen year or schedule")
    d = pd.DataFrame(plan["sites"]).rename(columns={"id": "STATION", "LON": "LONGITUDE",
        "LAT": "LATITUDE", "ELEV(M)": "ELEVATION"})
    if d.STATION.duplicated().any() or d.block.duplicated().any():
        raise ValueError("duplicate station or block")
    if not np.isfinite(d[["LONGITUDE", "LATITUDE", "ELEVATION"]].to_numpy(float)).all():
        raise ValueError("invalid query geometry")
    if not np.array_equal(np.asarray(blocks(d.LONGITUDE, d.LATITUDE)), d.block.to_numpy()):
        raise ValueError("wrong per-station block")
    if not np.array_equal(np.asarray(zones(d.LONGITUDE, d.LATITUDE)), d.zone.to_numpy()):
        raise ValueError("wrong per-station zone")
    d = d[["STATION", "LONGITUDE", "LATITUDE", "ELEVATION", "block", "zone", "band"]]
    q = d.merge(pd.DataFrame({"slot": schedule()}), how="cross")
    q["nominal_illumination"] = solar_regime(q)
    q = q[q.nominal_illumination.eq("night")].copy()
    q["day"] = q.slot.dt.strftime("%Y-%m-%d")
    q["fog"] = np.nan
    if q.duplicated(["STATION", "slot"]).any():
        raise ValueError("duplicate station-hour query")
    return q.reset_index(drop=True)


def run(spatial, pilot, previous, out):
    spatial, pilot, previous, out = map(pathlib.Path, (spatial, pilot, previous, out))
    out.mkdir(parents=True, exist_ok=True)
    paths = dict(crosswalk=spatial / "crosswalk.csv", metadata=spatial / "metadata/metadata.csv",
                 history=spatial / "metadata/history.csv", pilot_plan=pilot / "pilot_plan.csv",
                 previous_plan=previous / "plan.json")
    for key, path in paths.items():
        if sha256(path.read_bytes()) != INPUT_HASHES[key]:
            raise ValueError("frozen input identity " + key)
    old = json.loads(paths["previous_plan"].read_text())
    prior = json.loads((spatial / "plan.json").read_text())
    inventory = json.loads((spatial / "metadata/inventory/inventory.json").read_text())
    if (old["year"], len(old["excluded_ids"]), len(old["excluded_blocks"]), len(old["sites"])) != (2025, 3284, 2048, 0):
        raise ValueError("V0.30 exclusion frame identity")
    if not pd.DatetimeIndex(pd.to_datetime(old["schedule"], utc=True)).equals(schedule()):
        raise ValueError("V0.30 calendar identity")
    if prior["status"] != "fixed_2025_ghcnh_mountain_metadata_plan" or set(prior["excluded_blocks"]) != set(old["excluded_blocks"]):
        raise ValueError("V0.36 spatial frame identity")
    if sha256((spatial / "metadata/inventory/inventory.json").read_bytes()) != prior["inventory_sha256"]:
        raise ValueError("frozen inventory identity")
    cross = pd.read_csv(paths["crosswalk"], dtype={"id": str, "GHCN_ID": str}, keep_default_na=False)
    p = pd.read_csv(paths["pilot_plan"], dtype={"STATION": str, "GHCN_ID": str}, keep_default_na=False)
    if len(p) != 14 or p.STATION.duplicated().any() or p.GHCN_ID.duplicated().any():
        raise ValueError("V0.31 pilot identity")
    meta = pd.read_csv(paths["metadata"], dtype=str, keep_default_na=False)
    hist = pd.read_csv(paths["history"], dtype=str, keep_default_na=False)
    hist["id"] = hist.USAF.str.zfill(6) + hist.WBAN.str.zfill(5)
    for key in ("LAT", "LON", "ELEV(M)", "BEGIN", "END"):
        hist[key] = pd.to_numeric(hist[key], errors="coerce")
    pilot_ids, pilot_gids = set(p.STATION), set(p.GHCN_ID)
    pilot_blocks = set(blocks(p.LONGITUDE, p.LATITUDE))
    # Include both frozen pilot geometries and official successor metadata blocks.
    pm = meta[meta.GHCN_ID.isin(pilot_gids)]
    pilot_blocks.update(blocks(pd.to_numeric(pm.LONGITUDE), pd.to_numeric(pm.LATITUDE)))
    prior_blocks, prior_ids = set(old["excluded_blocks"]), set(old["excluded_ids"])
    candidates, before_pilot = eligible(cross, prior_blocks, pilot_ids, pilot_gids, pilot_blocks)
    q = choose(candidates)
    q["source_key"] = q.GHCN_ID.map(lambda gid: inventory["entries"][gid]["key"])
    q["prior_station_id_in_V030"] = q.id.isin(prior_ids)
    q["explicit_legacy_id_available"] = q.id.str.fullmatch(r"\d{11}")
    geometry = q.rename(columns={"id": "STATION", "LAT": "LATITUDE", "LON": "LONGITUDE", "ELEV(M)": "ELEVATION"})
    annotations = [aliases_for(r, meta, hist) for r in geometry.to_dict("records")]
    q["verified_aliases_2024_json"] = [json.dumps(x, sort_keys=True, separators=(",", ":")) for x in annotations]
    q["verified_alias_count_2024"] = list(map(len, annotations))
    checks = dict(pilot_station_overlap=len(set(q.id) & pilot_ids), pilot_ghcn_overlap=len(set(q.GHCN_ID) & pilot_gids),
                  pilot_block_overlap=len(set(q.block) & pilot_blocks), outside_prior_blocks=len(set(q.block) - prior_blocks),
                  duplicate_station_ids=int(q.id.duplicated().sum()), duplicate_ghcn_ids=int(q.GHCN_ID.duplicated().sum()),
                  duplicate_blocks=int(q.block.duplicated().sum()))
    if any(checks.values()):
        raise ValueError("temporal plan exclusion checks " + str(checks))
    fields = ["id", "GHCN_ID", "LAT", "LON", "ELEV(M)", "block", "zone", "band", "source_key",
              "prior_station_id_in_V030", "explicit_legacy_id_available", "verified_aliases_2024_json", "verified_alias_count_2024"]
    plan = dict(status="prespecified_2025_ghcnh_temporal_transfer_plan", year=2025,
        frame="previously_exposed_2degree_blocks", rank_seed=RANK_SEED,
        interpretation="A separate temporal transfer study specified after the V0.36 spatial gate failed. Prior blocks are allowed; prior block membership does not establish station-level training overlap.",
        schedule=old["schedule"], caps=CAP, sites=q[fields].to_dict("records"),
        excluded_ids=sorted(pilot_ids), excluded_ghcn_ids=sorted(pilot_gids), excluded_blocks=sorted(pilot_blocks),
        prior_exposed_blocks=old["excluded_blocks"], prior_exposed_ids=old["excluded_ids"],
        global_exclusion_checks=checks, input_sha256=INPUT_HASHES,
        spatial_plan_sha256=sha256((spatial / "plan.json").read_bytes()), inventory_sha256=prior["inventory_sha256"],
        aliases_annotation="verified_aliases_2024_json is metadata annotation only, using frozen V0.32 rules; acquisition must revalidate identities for 2025 and retain every planned station in its ledger.",
        subsequent_gate=dict(reference_known_fraction=.7, months_at_half_known=10, high_elevation_m=1500,
            high_sites=30, high_zones=5, high_positive_sites=5, retrieval_fraction=.8, primary_high_retrieval_fraction=.8),
        unchanged_spatial_result="V0.36 spatial holdout remains metadata_gate=false; this temporal result cannot be substituted for it.",
        outcome_selection=False)
    target = out / "metadata"
    target.mkdir(exist_ok=True)
    shutil.copyfile(paths["metadata"], target / "station_list.csv")
    shutil.copyfile(paths["history"], target / "legacy_history.csv")
    shutil.copyfile(paths["pilot_plan"], target / "excluded_pilot_plan.csv")
    (out / "plan.json").write_text(json.dumps(plan, indent=2, allow_nan=False))
    table = q[fields].rename(columns={"id": "STATION", "LAT": "LATITUDE", "LON": "LONGITUDE", "ELEV(M)": "ELEVATION"})
    table.to_csv(out / "plan.csv", index=False)
    queries = query_frame(plan)
    queries.to_csv(out / "queries.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    high = q[q.band.eq(2)]
    summary = dict(status=plan["status"], previous_block_candidates_before_pilot=before_pilot,
        candidates_after_pilot=len(candidates), planned=len(q), zones=int(q.zone.nunique()), high1500=len(high),
        high_zones=int(high.zone.nunique()), band_counts={str(k): int(v) for k, v in q.band.value_counts().items()},
        pilot_excluded_ids=len(pilot_ids), pilot_excluded_ghcn_ids=len(pilot_gids), pilot_excluded_blocks=len(pilot_blocks),
        selected_prior_station_ids=int(q.prior_station_id_in_V030.sum()),
        selected_with_metadata_alias_2024=int(q.verified_alias_count_2024.gt(0).sum()),
        high_with_metadata_alias_2024=int(high.verified_alias_count_2024.gt(0).sum()),
        night_queries=len(queries), metadata_gate=bool(len(high) >= 30 and high.zone.nunique() >= 5),
        global_exclusion_checks=checks, observed_coverage_evaluated=False, model_evaluation=False,
        plan_sha256=sha256((out / "plan.json").read_bytes()), plan_csv_sha256=sha256((out / "plan.csv").read_bytes()),
        queries_sha256=sha256((out / "queries.csv.gz").read_bytes()),
        warning="Metadata support only. No fresh 2025 observations were inspected. A temporal test in prior blocks is not an independent spatial validation; coverage and model evaluation remain pending.")
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    print(json.dumps(summary, allow_nan=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("spatial", "pilot", "previous", "out"):
        parser.add_argument("--" + key, required=True)
    run(**vars(parser.parse_args()))
