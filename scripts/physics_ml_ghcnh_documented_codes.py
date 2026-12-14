"""Documented GHCNh MW/AW parsing for the fixed legacy-label comparison.

Sources: NOAA ghcnh-present-weather-elements.pdf Table 5(a,b), SHA-256
55f9c98b473a0885a378259b563390e78308a671bbaff0ec8670f68cea1814dc;
ghcnh_DOCUMENTATION.pdf Table 3 (p. 13), SHA-256
df5694efdc2d498f006a343165bae65701d14809174b9bed660149bd4fe591b7.

This adapter retains the frozen bridge's station provenance and fog definition.
AU has a different coding scheme and is never converted. Source 999 remains
unsupported. These rules do not establish 2025 coverage or model accuracy.
"""
import numpy as np
import pandas as pd

from scripts.physics_ml_ghcnh_report_bridge import WX, candidate


# Exact tokens transcribed from the two separate official weather tables.
# Code 10 is absent from the archived MW table; do not infer a mapping for it.
MW_TOKENS = frozenset("""
00 01 02 03 FU:04 HZ:05 DU:06 DU:07 DU:08 DU:09 FG:11 FG:12
13 14 15 16 TS:17 SQ:18 FC:19 20 21 22 23 24 25 26 27 28 29
DU:30 DU:31 DU:32 DU:33 DU:34 DU:35 DRSN:36 DRSN:37 BLSN:38 BLSN:39
FG:40 FG:41 FG:42 FG:43 FG:44 FG:45 FG:46 FG:47 FG:48 FG:49
DZ:50 DZ:51 DZ:52 DZ:53 DZ:54 DZ:55 FZDZ:56 FZDZ:57 DZ:58 DZ:59
RA:60 RA:61 RA:62 RA:63 RA:64 RA:65 FZRA:66 FZRA:67 RA:68 RA:69
SN:70 SN:71 SN:72 SN:73 SN:74 SN:75 76 SG:77 SN:78 PL:79
SHRA:80 SHRA:81 SHRA:82 SHRASN:83 SHRASN:84 SHSN:85 SHSN:86
SH:87 SH:88 SH:89 SH:90 RA:91 RA:92 93 94 TS:95 TS:96 TS:97 TS:98 TS:99
""".split())

AW_TOKENS = frozenset("""
00 01 02 03 HZ:04 FU:05 DU:07 BR:10 11 12 SQ:18
20 21 22 23 24 25 26 27 28 29 FG:30 FG:31 FG:32 FG:33 FG:34 FG:35
40 41 42 43 44 45 46 47 48 DZ:50 DZ:51 DZ:52 DZ:53
FZDZ:54 FZDZ:55 FZDZ:56 DZ:57 DZ:58 RA:60 RA:61 RA:62 RA:63
FZRA:64 FZRA:65 FZRA:66 RA:67 RA:68 SN:70 SN:71 SN:72 SN:73
PL:74 PL:75 PL:76 SG:77 IC:78 80 SHRA:81 SHRA:82 SHRA:83 SHRA:84
SHSN:85 SHSN:86 SHSN:87 89 TS:90 TS:91 TS:92 TS-HAIL:93 TS:94 TS:95
TS+HAIL:96 +FC:99
""".split())

TOKENS = {"MW": MW_TOKENS, "AW": AW_TOKENS}
QC_ACCEPTED = {"343": frozenset({"0", "1", "4", "5"}),
               "220": frozenset({"1"}), "223": frozenset({"1"})}
INVALID_TOKEN = "UNSUPPORTED_WEATHER_TOKEN"
EXCLUDED_99 = "LEGACY_EXCLUDED_CODE_99"


def weather_token(value, family):
    """Return a legacy numeric string, blank, or a nonnumeric rejection marker.

    The marker preserves the distinction between absent and invalid weather.
    Code 99 is documented weather, but excluded by the frozen legacy <99 rule.
    Numeric suffixes and prefixes are accepted only as exact codebook pairs.
    """
    if family not in TOKENS:
        raise ValueError("unsupported weather family")
    if not isinstance(value, str):
        return INVALID_TOKEN
    token = value.strip()
    if token == "":
        return ""
    if token not in TOKENS[family]:
        return INVALID_TOKEN
    number = int(token.rsplit(":", 1)[-1])
    return str(number) if number < 99 else EXCLUDED_99


def quality_accepted(source, quality):
    """Apply only the documented policy for the three supported sources."""
    return str(quality).strip() in QC_ACCEPTED.get(str(source).strip(), ())


def prepare_documented_fields(d):
    """Copy the input and adapt supported fields to the frozen qc1 interface.

    Raw source, report and identity fields remain unchanged. Callers must retain
    the original frame/bytes as provenance. AU fields are untouched.
    """
    q = d.copy()
    required = {v + suffix for v in ["visibility"] + WX
                for suffix in ("", "_Quality_Code", "_Source_Code")}
    if not required <= set(q):
        raise ValueError("missing documented decoder fields")
    for v in ["visibility"] + WX:
        good = [quality_accepted(source, quality) for source, quality in
                zip(q[v + "_Source_Code"], q[v + "_Quality_Code"])]
        q[v + "_Quality_Code"] = np.where(good, "1", "2")
        if v in WX:
            family = "MW" if v.startswith("pres_wx_MW") else "AW"
            q[v] = q[v].map(lambda value: weather_token(value, family))
    return q


def validate_archive_identity(d, ghcn_id, year):
    """Validate actual archive station fields and calendar, not injected aliases.

    Archived PSV versions use STATION or Station_ID. When both are present,
    both must identify the requested GHCN station. The separately injected
    GHCN_ID and ISD_STATION fields are deliberately not used as evidence.
    """
    if d.empty:
        raise ValueError("empty successor archive")
    identity_fields = [v for v in ("STATION", "Station_ID") if v in d]
    if not identity_fields:
        raise ValueError("missing actual successor station identifier")
    expected = str(ghcn_id).strip()
    if not expected:
        raise ValueError("empty requested GHCN station identifier")
    for v in identity_fields:
        if not d[v].astype(str).str.strip().eq(expected).all():
            raise ValueError("successor archive station mismatch: " + v)
    if not {"Year", "time"} <= set(d):
        raise ValueError("missing successor archive calendar fields")
    actual_year = pd.to_numeric(d.Year, errors="coerce")
    time = pd.to_datetime(d.time, utc=True, errors="coerce")
    if not actual_year.eq(year).all() or not time.dt.year.eq(year).all():
        raise ValueError("successor archive year mismatch or invalid time")


def documented_candidate(d, r, aliases, year=2024):
    """Decode using documented tokens/QC without editing the frozen bridge.

    Requires actual archive identity and calendar fields. Source-ID aliases
    must already have been established independently from station metadata.
    """
    validate_archive_identity(d, r["GHCN_ID"], year)
    q = prepare_documented_fields(d)
    q["time"] = pd.to_datetime(q.time, utc=True, errors="raise")
    out = candidate(q, r, aliases, "qc1")
    # A report late on 31 December can round into the following year's grid.
    return out[out.slot.dt.year.eq(year)].copy()
