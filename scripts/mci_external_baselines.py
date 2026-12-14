#!/usr/bin/env python3
"""Freeze and sample published cloud-cover comparators, without reading outcomes.

Both products measure column cloud cover, not ground immersion. EarthEnv is a
daytime monthly climatology; CHELSA supplies monthly, all-time cloud area
fractions. This module acquires native-cell values only. It does not score,
train, impute observations, or claim that their temporal supports are equivalent.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import hashlib
import json
import math
from pathlib import Path
import re
import time
import xml.etree.ElementTree as ET

import numpy as np
import requests
import rasterio
from rasterio.windows import Window


CHELSA_BUCKET = "https://zhc-c.s3.cloud.switch.ch/chelsav2/"
CHELSA_PREFIX = "GLOBAL/monthly/clt/"
CHELSA_METADATA = "https://www.envidat.ch/api/3/action/package_show?id=bioclim_plus"
FIGSHARE_API = "https://api.figshare.com/v2/articles/1531955/versions/1"
PAPER_CHELSA = "https://essd.copernicus.org/articles/14/5573/2022/"
PAPER_EARTHENV = "https://journals.plos.org/plosbiology/article?id=10.1371/journal.pbio.1002415"
DEFAULT_YEARS = (1995, 2005, 2015, 2018)
PRODUCT_EARTHENV = "earthenv_modis_figshare_v1"
PRODUCT_CHELSA = "chelsa_bioclim_plus_clt_v2_1"
TRANSIENT_HTTP_STATUSES = {429, 500, 502, 503, 504}


class SourceRangeError(ValueError):
    def __init__(self, message, attempts):
        super().__init__(message)
        self.attempts = attempts


class PublicNoAuth(requests.auth.AuthBase):
    def __call__(self, request):
        request.headers.pop("Authorization", None)
        return request


def sha256_bytes(value):
    return hashlib.sha256(value).hexdigest()


def canonical_sha256(value):
    return sha256_bytes(json.dumps(value, sort_keys=True, separators=(",", ":")).encode())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temp.replace(path)


def load_stations(path):
    """Retain the frozen ID/coordinate ordering, including leading zero IDs."""
    with Path(path).open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    stations = []
    for row in rows:
        item = {key: row[key] for key in ("station_id", "region")}
        item.update({key: float(row[key]) for key in ("latitude", "longitude", "elevation_m")})
        if not (-90 <= item["latitude"] <= 90 and -180 <= item["longitude"] <= 180):
            raise ValueError("Station outside geographic coordinate bounds")
        if not all(math.isfinite(item[key]) for key in ("latitude", "longitude", "elevation_m")):
            raise ValueError("Non-finite station metadata")
        stations.append(item)
    if len({s["station_id"] for s in stations}) != len(stations) or not stations:
        raise ValueError("Station IDs must be unique and nonempty")
    return stations


def parse_listing(body):
    root = ET.fromstring(body)
    ns = {"s": root.tag.split("}")[0][1:]}
    if root.findtext("s:IsTruncated", namespaces=ns) != "false":
        raise ValueError("Source listing is truncated; pagination required before freezing")
    records = {}
    for node in root.findall("s:Contents", ns):
        key = node.findtext("s:Key", namespaces=ns)
        records[key] = {
            "size_bytes": int(node.findtext("s:Size", namespaces=ns)),
            "etag": node.findtext("s:ETag", namespaces=ns).strip('"'),
            "last_modified": node.findtext("s:LastModified", namespaces=ns),
        }
    return records


def make_catalog(station_file, figshare, chelsa_metadata, listing_body, years=DEFAULT_YEARS):
    """Build from primary metadata alone; no outcome, model, or score inputs."""
    stations = load_stations(station_file)
    years = sorted(set(int(y) for y in years))
    if not years or any(y < 1980 or y > 2018 for y in years):
        raise ValueError("This release is restricted to the documented 1980–2018 time series")
    if figshare["id"] != 1531955 or figshare["version"] != 1:
        raise ValueError("Unexpected Figshare article/version")
    if chelsa_metadata.get("name") != "bioclim_plus" or chelsa_metadata.get("doi") != "10.16904/envidat.332":
        raise ValueError("Unexpected CHELSA dataset identity")
    published_buckets = " ".join(str(r.get("url", "")) for r in chelsa_metadata["resources"])
    if CHELSA_BUCKET.rstrip("/") not in published_buckets:
        raise ValueError("Frozen bucket is not linked by the official EnviDat dataset")
    listing = parse_listing(listing_body)
    files = []
    for month in range(1, 13):
        name = f"MCD09_mean_{month:02d}.tif"
        matches = [f for f in figshare["files"] if f["name"] == name]
        if len(matches) != 1:
            raise ValueError(f"Missing/ambiguous published file: {name}")
        f = matches[0]
        if f["download_url"] != f"https://ndownloader.figshare.com/files/{f['id']}":
            raise ValueError("Unexpected Figshare download URL")
        files.append({
            "file_id": f"earthenv_{month:02d}", "product": PRODUCT_EARTHENV,
            "year": None, "month": month, "name": name, "url": f["download_url"],
            "figshare_file_id": f["id"], "size_bytes": f["size"],
            "publisher_md5": f["computed_md5"], "md5_locally_verified": False,
        })
    for year in years:
        for month in range(1, 13):
            name = f"CHELSA_clt_{month:02d}_{year}_V.2.1.tif"
            key = CHELSA_PREFIX + name
            if key not in listing:
                raise ValueError(f"Missing published CHELSA file: {key}")
            files.append({
                "file_id": f"chelsa_{year}_{month:02d}", "product": PRODUCT_CHELSA,
                "year": year, "month": month, "name": name, "url": CHELSA_BUCKET + key,
                "object_key": key, **listing[key],
            })
    return {
        "catalog_id": "mci-external-cloud-baselines-1", "schema_version": 1,
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "selection": "Fixed products, all 12 months, and pre-existing 17-station coordinates; no station labels or outcome scores are read by this module.",
        "previous_outcome_exposure": "1995/2015 development and 2005/2018 transfer outcomes already existed before this catalog; later comparisons are descriptive and are not new untouched validation.",
        "station_file": str(station_file), "station_file_sha256": sha256_bytes(Path(station_file).read_bytes()),
        "stations": stations, "years": years, "sampling": "Containing native raster cell at frozen longitude/latitude; no interpolation, elevation relocation, or outcome-based neighborhood selection.",
        "products": {
            PRODUCT_EARTHENV: {
                "name": "Wilson & Jetz MODIS Cloud Climatology, author Figshare v1",
                "doi": "10.6084/m9.figshare.1531955.v1", "paper": PAPER_EARTHENV,
                "metadata_url": FIGSHARE_API,
                "target": "Midday column cloud detection frequency from combined Terra/Aqua MODIS",
                "temporal_type": "monthly_climatology", "diel_support": "daytime_satellite_overpasses",
                "local_overpass_hours": [10.5, 13.5],
                "paper_input_period": "2000-02 through 2014-03",
                "publisher_description_period": "2000–2014",
                "embedded_tiff_period": "2000–2013",
                "period_metadata_conflict": True,
                "period_matching": "A 2005 sample is only an overlap-year diagnostic, not a period-matched climatology. 1995/2015/2018 are outside even the published source period. No night or trend validation.",
                "shape": [21600, 43200], "resolution_degrees": 1 / 120,
                "transform": [1 / 120, 0, -180, 0, -1 / 120, 90],
                "expected_band_scale": 1.0, "raw_to_percent": 0.01,
                "scaling_source": "Figshare author description: divide stored value by 100 for percent; TIFF band scale is 1.",
                "license": "EarthEnv website states CC BY-NC 4.0; Figshare v1 license fields are null. Full rasters are not redistributed here.",
                "caveat": "Author-published archive explicitly cited by the paper; not asserted byte-identical to the inaccessible current EarthEnv MODCF endpoint.",
            },
            PRODUCT_CHELSA: {
                "name": "CHELSA-BIOCLIM+ monthly clt V2.1 (EnviDat 332 legacy bucket)",
                "doi": "10.16904/envidat.332", "paper": PAPER_CHELSA,
                "metadata_url": CHELSA_METADATA,
                "target": "Monthly cloud area fraction across the whole atmospheric column",
                "temporal_type": "monthly_time_series", "diel_support": "all_hours_monthly_aggregate",
                "documented_period": "1980–2018", "public_bucket_period": "1979–2019",
                "period_matching": "Exact year/month is available for all four frozen years. No hour or day/night-specific product is provided.",
                "shape": [7201, 14401], "resolution_degrees": 0.02499999,
                "transform": [0.02499999, 0, -180.02485599000002, 0, -0.02499999, 89.99992800000001],
                "resolution_note": "1.5 arcmin (approximately 3 km at equator), explicitly stated for clt in the paper. The generic 30 arcsec product description has this variable-specific exception.",
                "expected_band_scale": 0.01, "raw_to_percent": 0.01,
                "scaling_source": "CHELSA-BIOCLIM+ technical specification monthly clt: percent, scale 0.01, offset 0; agrees with TIFF band scale.",
                "license": chelsa_metadata.get("license_id"),
                "caveat": "Uses ERA5 and terrain/wind downscaling; an external product comparator, not an independent observational truth.",
            },
        },
        "files": files,
        "primary_metadata_sha256": {
            "figshare_json_canonical": canonical_sha256(figshare),
            "chelsa_json_canonical": canonical_sha256(chelsa_metadata),
            "chelsa_listing": sha256_bytes(listing_body if isinstance(listing_body, bytes) else listing_body.encode()),
        },
        "release_ready": False,
    }


def freeze(station_file, output, years):
    if Path(output).exists():
        raise ValueError("Refusing to overwrite an existing frozen catalog; choose a new catalog path")
    response = requests.get(FIGSHARE_API, timeout=(10, 40), auth=PublicNoAuth())
    response.raise_for_status()
    figshare = response.json()
    response = requests.get(CHELSA_METADATA, timeout=(10, 40), auth=PublicNoAuth())
    response.raise_for_status()
    payload = response.json()
    if not payload.get("success"):
        raise ValueError("EnviDat metadata request failed")
    response = requests.get(CHELSA_BUCKET, params={"prefix": CHELSA_PREFIX, "max-keys": 1000}, timeout=(10, 40), auth=PublicNoAuth())
    response.raise_for_status()
    catalog = make_catalog(station_file, figshare, payload["result"], response.content, years)
    write_json(output, catalog)
    return catalog


def validate_raster_metadata(ds, product):
    if ds.count != 1 or ds.dtypes != ("uint16",) or ds.crs != rasterio.crs.CRS.from_epsg(4326):
        raise ValueError("Unexpected raster bands/type/CRS")
    if list(ds.shape) != product["shape"]:
        raise ValueError("Unexpected raster dimensions")
    if not np.allclose(tuple(ds.transform)[:6], product["transform"], rtol=0, atol=1e-8):
        raise ValueError("Unexpected raster grid/registration")
    if not math.isclose(ds.scales[0], product["expected_band_scale"], rel_tol=0, abs_tol=1e-12):
        raise ValueError("Unexpected band scaling; refusing a silent unit conversion")
    if ds.offsets[0] != 0 or ds.nodata != 65535:
        raise ValueError("Unexpected offset/nodata convention")


def raw_to_fraction(raw, masked, product):
    if masked:
        return None
    raw = float(raw)
    if not math.isfinite(raw) or raw < 0 or raw > 10000 or raw != int(raw):
        raise ValueError(f"Invalid raw cloud percentage encoding: {raw}")
    return raw * product["raw_to_percent"] / 100.0


def sample_station(ds, station, product):
    row, col = ds.index(station["longitude"], station["latitude"])
    if not (0 <= row < ds.height and 0 <= col < ds.width):
        return dict(raw_value=None, cloud_fraction=None, cloud_percent=None, pixel_row=None,
                    pixel_col=None, pixel_center_latitude=None, pixel_center_longitude=None,
                    value_status="outside_raster")
    value = ds.read(1, window=Window(col, row, 1, 1), masked=True)
    is_missing = bool(np.ma.getmaskarray(value)[0, 0])
    fraction = raw_to_fraction(value.data[0, 0], is_missing, product)
    center_x, center_y = ds.xy(row, col)
    return dict(raw_value=None if is_missing else int(value.data[0, 0]), cloud_fraction=fraction,
                cloud_percent=None if fraction is None else fraction * 100,
                pixel_row=int(row), pixel_col=int(col), pixel_center_latitude=center_y,
                pixel_center_longitude=center_x, value_status="nodata" if is_missing else "valid")


def range_preflight(source, get=requests.get, *, sleep=time.sleep, record_attempt=None):
    """Require a bounded HTTP range, size, and (for S3) the frozen object ETag."""
    attempts = []
    for attempt in range(1, 4):
        response = None
        retry = False
        detail = {"attempt": attempt, "url": source["url"],
                  "started_at_utc": datetime.now(timezone.utc).isoformat()}
        try:
            response = get(source["url"], headers={"Range": "bytes=0-16383", "Accept-Encoding": "identity"},
                           stream=True, timeout=(10, 45), auth=PublicNoAuth())
            status = int(response.status_code)
            detail["http_status"] = status
            if status in TRANSIENT_HTTP_STATUSES and attempt < 3:
                delay = float(2 ** (attempt - 1))
                retry_after = response.headers.get("Retry-After")
                if retry_after:
                    try:
                        wait = float(retry_after)
                    except ValueError:
                        wait = (parsedate_to_datetime(retry_after) - datetime.now(timezone.utc)).total_seconds()
                    if not math.isfinite(wait) or wait > 30:
                        raise ValueError("Retry-After exceeds the bounded wait; no immediate retry")
                    delay = max(delay, wait)
                detail.update(outcome="retry_transient_http", wait_seconds=delay)
                retry = True
            else:
                if status != 206:
                    raise ValueError(f"Source HTTP range request returned {status}; expected 206")
                header = response.headers.get("Content-Range", "")
                match = re.fullmatch(r"bytes 0-16383/(\d+)", header)
                if not match or int(match.group(1)) != source["size_bytes"]:
                    raise ValueError("Source size/range differs from frozen catalog")
                etag = response.headers.get("ETag", "").strip('"')
                if source.get("etag") and etag != source["etag"]:
                    raise ValueError("Source ETag differs from frozen catalog")
                body = response.raw.read(16385)
                if len(body) != 16384:
                    raise ValueError("Truncated or oversized source range")
                result = {"status": 206, "content_range": header, "etag": etag,
                          "header_bytes": len(body), "header_sha256": sha256_bytes(body),
                          "full_raster_locally_hashed": False}
                detail["outcome"] = "verified_range"
        except Exception as error:
            detail.update(outcome="failed_without_retry", error_type=type(error).__name__, error=str(error))
            raise SourceRangeError(str(error), attempts + [detail]) from error
        finally:
            if response is not None:
                response.close()
            attempts.append(detail)
            if record_attempt is not None:
                record_attempt(detail)
        if retry:
            sleep(delay)
        else:
            return dict(result, attempts=attempts)
    raise AssertionError("Unreachable retry state")


def extract_one(source, catalog, cache_dir):
    start = time.monotonic()
    cache = Path(cache_dir) / f"{source['file_id']}.json"
    catalog_hash = canonical_sha256(catalog)
    if cache.exists():
        existing = json.loads(cache.read_text())
        if existing.get("catalog_sha256") != catalog_hash or existing.get("source") != source:
            raise ValueError("Cache belongs to a different catalog")
        if len(existing.get("points", [])) != len(catalog["stations"]):
            raise ValueError("Incomplete cached point records")
        return existing
    attempts_path = Path(cache_dir) / "http_attempts" / f"{source['file_id']}.jsonl"
    attempts_path.parent.mkdir(parents=True, exist_ok=True)

    def record_attempt(detail):
        with attempts_path.open("a") as handle:
            handle.write(json.dumps(dict(file_id=source["file_id"], catalog_sha256=catalog_hash,
                                         **detail), sort_keys=True) + "\n")

    check = range_preflight(source, record_attempt=record_attempt)
    product = catalog["products"][source["product"]]
    points = []
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_TIMEOUT="45",
                      GDAL_HTTP_MAX_RETRY="1", GDAL_HTTP_RETRY_DELAY="1", CPL_VSIL_CURL_USE_HEAD="NO",
                      GDAL_HTTP_NETRC="NO"):
        with rasterio.open(source["url"]) as ds:
            validate_raster_metadata(ds, product)
            metadata = dict(shape=list(ds.shape), crs=str(ds.crs), transform=list(ds.transform)[:6],
                            dtype=ds.dtypes[0], nodata=ds.nodata, band_scale=ds.scales[0],
                            band_offset=ds.offsets[0], block_shape=list(ds.block_shapes[0]),
                            tags=ds.tags(), band_tags=ds.tags(1))
            for station in catalog["stations"]:
                points.append({"product": source["product"], "file_id": source["file_id"],
                               **station, "year": source["year"], "month": source["month"],
                               "temporal_type": product["temporal_type"], "diel_support": product["diel_support"],
                               **sample_station(ds, station, product)})
    result = dict(source=source, catalog_sha256=catalog_hash, http_range=check,
                  sampled_at_utc=datetime.now(timezone.utc).isoformat(), elapsed_seconds=time.monotonic() - start,
                  raster_metadata=metadata, points=points)
    write_json(cache, result)
    return result


def extract(catalog_path, out_dir, workers=3):
    if workers < 1 or workers > 4:
        raise ValueError("Use 1–4 parallel source reads")
    catalog = json.loads(Path(catalog_path).read_text())
    station_file = Path(catalog["station_file"])
    if not station_file.exists() or sha256_bytes(station_file.read_bytes()) != catalog["station_file_sha256"]:
        raise ValueError("Frozen station file is missing or has changed")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    completed, failures = [], []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        jobs = {executor.submit(extract_one, source, catalog, out_dir / "cache"): source for source in catalog["files"]}
        for future in as_completed(jobs):
            source = jobs[future]
            try:
                result = future.result()
                completed.append(result)
                print(json.dumps({"file_id": source["file_id"], "status": "ok", "points": len(result["points"])}), flush=True)
            except Exception as error:
                failures.append({"file_id": source["file_id"], "type": type(error).__name__, "error": str(error),
                                 "http_attempts": getattr(error, "attempts", [])})
                print(json.dumps({"file_id": source["file_id"], "status": "failed", "type": type(error).__name__}), flush=True)
    completed.sort(key=lambda x: x["source"]["file_id"])
    points = [p for result in completed for p in result["points"]]
    if points:
        target = out_dir / "station_points.csv"
        with target.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(points[0]))
            writer.writeheader()
            writer.writerows(points)
    summary = {
        "catalog_id": catalog["catalog_id"], "catalog_sha256": canonical_sha256(catalog),
        "expected_files": len(catalog["files"]), "successful_files": len(completed),
        "expected_points": len(catalog["files"]) * len(catalog["stations"]), "point_rows": len(points),
        "valid_points": sum(p["value_status"] == "valid" for p in points),
        "missing_points": sum(p["value_status"] != "valid" for p in points), "failures": failures,
        "complete": not failures and len(completed) == len(catalog["files"]),
        "point_table_sha256": sha256_bytes((out_dir / "station_points.csv").read_bytes()) if points else None,
        "evaluation_executed": False, "release_ready": False,
        "provenance": [{k: v for k, v in item.items() if k != "points"} for item in completed],
    }
    write_json(out_dir / "acquisition_summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    freeze_parser = sub.add_parser("freeze")
    freeze_parser.add_argument("--stations", default="docs/mci_transfer/station_terrain.csv")
    freeze_parser.add_argument("--catalog", default="docs/mci_external_baselines/source_catalog.json")
    freeze_parser.add_argument("--years", type=int, nargs="+", default=DEFAULT_YEARS)
    extract_parser = sub.add_parser("extract")
    extract_parser.add_argument("--catalog", default="docs/mci_external_baselines/source_catalog.json")
    extract_parser.add_argument("--out", default="results/mci_external_baselines/extract")
    extract_parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if args.command == "freeze":
        catalog = freeze(args.stations, args.catalog, args.years)
        print(json.dumps({"catalog": args.catalog, "files": len(catalog["files"]), "stations": len(catalog["stations"])}))
    else:
        summary = extract(args.catalog, args.out, args.workers)
        print(json.dumps({k: v for k, v in summary.items() if k != "provenance"}))
        if not summary["complete"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
