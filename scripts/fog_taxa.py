"""Positive control: can the kiri cloud layers detect fog/humidity-dependent taxa? (docs/FOG_TAXA_PLAN.md)

  probe    GBIF taxon keys and Japanese record counts
"""
from __future__ import annotations

import json
import sys
import time

import requests

API = "https://api.gbif.org/v1"
NAMES = {"Hymenophyllaceae": ("FAMILY", "Plantae"), "Polypodiopsida": ("CLASS", "Plantae"),
         "Usnea": ("GENUS", "Fungi"), "Parmeliaceae": ("FAMILY", "Fungi"), "Dryopteridaceae": ("FAMILY", "Plantae")}


def get(path, **params):
    for k in range(5):
        try:
            r = requests.get(f"{API}/{path}", params=params, timeout=(15, 90))
            r.raise_for_status()
            return r.json()
        except Exception:  # noqa: BLE001
            if k == 4:
                raise
            time.sleep(5 * (k + 1))


def probe():
    out = {}
    for name, (rank, kingdom) in NAMES.items():
        m = get("species/match", name=name, rank=rank, kingdom=kingdom, strict="true")
        key = m.get("usageKey")
        base = dict(country="JP", hasCoordinate="true", hasGeospatialIssue="false", taxonKey=key, limit=0)
        tot = get("occurrence/search", **base)["count"]
        u5 = get("occurrence/search", coordinateUncertaintyInMeters="0,5000", **base)["count"]
        f = get("occurrence/search", facet="basisOfRecord", **base)["facets"]
        basis = {c["name"]: c["count"] for c in f[0]["counts"]} if f else {}
        out[name] = dict(key=key, match=m.get("matchType"), canonical=m.get("canonicalName"), total=tot, unc_le_5km=u5, basis=basis)
        print(name, json.dumps(out[name], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    {"probe": probe}[sys.argv[1]]()
