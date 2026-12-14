"""Bounded, anonymous acquisition probe for the held-out Luquillo release.

This is an acquisition audit, never a model fit or an independent validation.
The two metadata URLs come from the official USGS/data.gov catalogs. Attachment
URLs must occur in the returned ScienceBase item; no filenames are guessed.
See https://www.usgs.gov/sciencebase-instructions-and-documentation/item-core-model
for the public ``?format=json`` endpoint and files/webLinks fields.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import time
from urllib.parse import urljoin, urlsplit
import xml.etree.ElementTree as ET
import zipfile

import requests


ITEM_ID = "5f7cc24f82ce1d74e7db5531"
JSON_URL = f"https://www.sciencebase.gov/catalog/item/{ITEM_ID}?format=json"
XML_URL = f"https://data.usgs.gov/datacatalog/metadata/USGS.{ITEM_ID}.xml"
SUFFIXES = {".csv", ".tsv", ".txt", ".xml", ".json", ".zip", ".gz", ".xlsx", ".pdf"}


class PublicNoAuth(requests.auth.AuthBase):
    """Keep normal proxy/TLS settings without loading netrc credentials."""

    def __call__(self, request):
        request.headers.pop("Authorization", None)
        return request


def allowed_url(url):
    """Only public HTTPS USGS/ScienceBase or catalog-linked S3 endpoints."""
    try:
        u = urlsplit(url)
        host = (u.hostname or "").lower()
        return (u.scheme == "https" and not u.username and not u.password
                and u.port in (None, 443)
                and (host in {"sciencebase.gov", "usgs.gov"}
                     or host.endswith(".sciencebase.gov")
                     or host.endswith(".usgs.gov")
                     or host.endswith(".amazonaws.com")))
    except (ValueError, TypeError):
        return False


def safe_name(name, index):
    value = PurePosixPath(str(name).replace("\\", "/")).name
    value = re.sub(r"[^A-Za-z0-9._-]", "_", value)[:160]
    if value in {"", ".", ".."}:
        value = "attachment.bin"
    return f"{index:03d}_{value}"


def fetch_response(url, destination, out, limit, get):
    """Retain at most limit decoded bytes; never treat a prefix as a file."""
    start = time.monotonic()
    rec = dict(url=url, fetched_at_utc=datetime.now(timezone.utc).isoformat(),
               status="not_requested", complete=False, bytes=0, redirects=[])
    current = url
    for redirect in range(4):
        if not allowed_url(current):
            rec["status"] = "url_not_allowed"
            break
        response = None
        try:
            response = get(current, stream=True, timeout=(10, 25),
                           allow_redirects=False, auth=PublicNoAuth())
            rec.update(http_status=int(response.status_code), final_url=current,
                       content_type=response.headers.get("Content-Type"))
            if response.status_code in {301, 302, 303, 307, 308}:
                target = urljoin(current, response.headers.get("Location", ""))
                rec["redirects"].append(dict(url=current, status=response.status_code, location=target))
                if not allowed_url(target):
                    rec["status"] = "redirect_not_allowed"
                    break
                if redirect == 3:
                    rec["status"] = "redirect_limit"
                    break
                current = target
                continue
            pieces, nbytes, truncated = [], 0, False
            for part in response.iter_content(chunk_size=65536):
                if not part:
                    continue
                remaining = limit - nbytes
                if len(part) > remaining:
                    pieces.append(part[:remaining])
                    nbytes += remaining
                    truncated = True
                    break
                pieces.append(part)
                nbytes += len(part)
            body = b"".join(pieces)
            rec.update(bytes=nbytes, sha256=hashlib.sha256(body).hexdigest(),
                       sha256_scope="prefix" if truncated else "complete_response")
            if truncated:
                rec["status"] = "size_limit"
            elif response.status_code != 200:
                rec.update(status="http_error", complete=True)
                error_path = destination.with_suffix(destination.suffix + ".http-response")
                error_path.parent.mkdir(parents=True, exist_ok=True)
                error_path.write_bytes(body)
                rec["file"] = str(error_path.relative_to(out))
            else:
                rec.update(status="downloaded", complete=True)
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(body)
                rec["file"] = str(destination.relative_to(out))
            rec["seconds"] = time.monotonic() - start
            return rec, body if rec["status"] == "downloaded" else None
        except requests.RequestException as exc:
            rec.update(status="request_failed", error=repr(exc))
            break
        finally:
            if response is not None:
                response.close()
    rec["seconds"] = time.monotonic() - start
    return rec, None


def attachment_links(item):
    """Use actual download links from the documented item model only."""
    result, seen = [], set()
    files = item.get("files", [])
    if not isinstance(files, list):
        files = []
    links = item.get("webLinks", [])
    if not isinstance(links, list):
        links = []
    candidates = [(f, "files") for f in files if isinstance(f, dict)]
    candidates += [(f, "webLinks") for f in links if isinstance(f, dict)
                   and str(f.get("type", "")).lower() == "download" and not f.get("hidden", False)]
    for f, field in candidates:
        url = f.get("downloadUri") or f.get("url") or f.get("uri")
        if not isinstance(url, str) or not url or url in seen:
            continue
        seen.add(url)
        try:
            fallback_name = PurePosixPath(urlsplit(url).path).name
        except ValueError:
            fallback_name = ""
        name = f.get("name") or fallback_name or "attachment.bin"
        size = f.get("size")
        try:
            size = int(size) if size is not None else None
        except (ValueError, TypeError):
            size = None
        result.append(dict(url=url, name=str(name), declared_size_bytes=size,
                           content_type=f.get("contentType"), source_field=field))
    return result


def inspect_file(body, name):
    """Structural counts only; do not infer timezones or immersion labels."""
    result = dict(timezone=None, label_mapping=None, observation_row_count=None,
                  semantics_verified=False)
    suffix = Path(name).suffix.lower()
    try:
        if suffix in {".csv", ".tsv"}:
            try:
                text, encoding = body.decode("utf-8-sig"), "utf-8-sig"
            except UnicodeDecodeError:
                text, encoding = body.decode("latin1"), "latin1"
            count, widths, first = 0, set(), None
            for row in csv.reader(io.StringIO(text), delimiter="\t" if suffix == ".tsv" else ","):
                if not any(x.strip() for x in row):
                    continue
                if first is None:
                    first = [x[:512] for x in row[:64]]
                count += 1
                widths.add(len(row))
            result.update(nonempty_csv_records=count, first_record=first, encoding_used=encoding,
                          rectangular_csv=len(widths) == 1,
                          csv_column_counts=sorted(widths),
                          count_note="Physical CSV records including the first; not validated observation rows")
        elif suffix == ".zip":
            with zipfile.ZipFile(io.BytesIO(body)) as archive:
                members = archive.infolist()
                result.update(archive_members=len(members), extracted=False,
                              first_members=[dict(name=x.filename, uncompressed_bytes=x.file_size)
                                             for x in members[:50]])
    except (UnicodeError, csv.Error, zipfile.BadZipFile, OSError) as exc:
        result["inspection_error"] = repr(exc)
    return result


def run_probe(out, download_files=False, max_file_bytes=20_000_000,
              max_total_bytes=50_000_000, max_metadata_bytes=5_000_000, get=None):
    if min(max_file_bytes, max_total_bytes, max_metadata_bytes) <= 0:
        raise ValueError("positive download size limits required")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError("use a new empty output directory to avoid mixing acquisition attempts")
    get = requests.get if get is None else get
    requests_log, downloads, item = [], [], None
    json_valid, xml_valid = False, False
    for kind, url, filename in [("sciencebase_json", JSON_URL, "sciencebase_item.json"),
                                ("usgs_xml", XML_URL, "usgs_metadata.xml")]:
        rec, body = fetch_response(url, out / filename, out, max_metadata_bytes, get)
        rec["kind"] = kind
        if body is not None:
            try:
                if kind == "sciencebase_json":
                    parsed = json.loads(body)
                    if not isinstance(parsed, dict) or parsed.get("id") != ITEM_ID:
                        raise ValueError("returned JSON does not identify the requested ScienceBase item")
                    item, json_valid = parsed, True
                else:
                    if b"<!DOCTYPE" in body.upper() or b"<!ENTITY" in body.upper():
                        raise ValueError("XML external/declared entities are not accepted")
                    root = ET.fromstring(body)
                    if root.tag.rsplit("}", 1)[-1].lower() not in {"metadata", "md_metadata", "mi_metadata"}:
                        raise ValueError("not a recognized metadata XML root")
                    xml_valid = True
                rec["metadata_parsed"] = True
            except (ValueError, ET.ParseError) as exc:
                rec.update(metadata_parsed=False, metadata_error=str(exc))
        requests_log.append(rec)
    remaining = max_total_bytes
    attached = attachment_links(item) if item is not None else []
    for i, source in enumerate(attached):
        rec = dict(source, status="metadata_only")
        if not allowed_url(source["url"]):
            rec["status"] = "url_not_allowed"
        elif Path(source["name"]).suffix.lower() not in SUFFIXES:
            rec["status"] = "unsupported_file_type"
        elif not download_files:
            pass
        elif remaining <= 0:
            rec["status"] = "total_size_limit"
        elif source["declared_size_bytes"] is not None and source["declared_size_bytes"] > min(max_file_bytes, remaining):
            rec["status"] = "declared_size_exceeds_remaining_budget"
        else:
            destination = out / "attachments" / safe_name(source["name"], i)
            fetched, body = fetch_response(source["url"], destination, out,
                                           min(max_file_bytes, remaining), get)
            requests_log.append({**fetched, "kind": "attachment"})
            rec.update(fetched)
            remaining -= fetched["bytes"]
            if body is not None:
                rec["inspection"] = inspect_file(body, source["name"])
        downloads.append(rec)
    acquired = sum(r["status"] == "downloaded" for r in downloads)
    status = ("files_acquired_semantics_unverified" if acquired else
              "metadata_only" if json_valid or xml_valid else "source_unavailable")
    summary = dict(schema_version=1, doi="10.5066/P9UQCN4T", sciencebase_item=ITEM_ID,
                   status=status, sciencebase_json_valid=json_valid, usgs_xml_valid=xml_valid,
                   source_has_children=item.get("hasChildren") if item else None,
                   child_items_requested=False, acquired_files=acquired,
                   validated_observation_rows=0, external_validation_executed=False,
                   used_for_training=False, used_for_tuning=False, release_ready=False,
                   limits=dict(file_bytes=max_file_bytes, total_attachment_bytes=max_total_bytes,
                               metadata_response_bytes=max_metadata_bytes),
                   download_files_requested=bool(download_files),
                   semantics_note="Downloaded file presence does not validate labels, timestamps, site identity or row eligibility.",
                   requests=requests_log, downloads=downloads)
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, help="new empty directory for this acquisition attempt")
    parser.add_argument("--download-files", action="store_true")
    parser.add_argument("--max-file-bytes", type=int, default=20_000_000)
    parser.add_argument("--max-total-bytes", type=int, default=50_000_000)
    args = parser.parse_args()
    summary = run_probe(args.out, args.download_files, args.max_file_bytes, args.max_total_bytes)
    print(json.dumps({k: summary[k] for k in ["status", "acquired_files", "validated_observation_rows",
                                            "external_validation_executed", "release_ready"]}))
    # Expected source unavailability is an audited result, not a validation pass.
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
