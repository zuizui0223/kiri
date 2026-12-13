import unittest
import pathlib
import tempfile
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts.physics_ml_ghcnh_report_bridge import WX
from scripts.physics_ml_ghcnh_temporal_reference import (
    GATES, acquire, aliases_for_year, failed_station, frequency_bounds, query_frame,
    schedule, station_reference, support_report,
    validate_declared_gates, verified_bytes,
)


class TemporalReferenceTest(unittest.TestCase):
    def setUp(self):
        self.r = dict(STATION="12345099999", GHCN_ID="XXM00012345",
            LONGITUDE=20., LATITUDE=30., ELEVATION=1700., zone="2:3", block="10:15", band=2)
        self.meta = pd.DataFrame([dict(GHCN_ID=self.r["GHCN_ID"], WMO_ID="12345", ICAO="ABCD",
            LONGITUDE="20", LATITUDE="30", ELEVATION="1700")])
        self.hist = pd.DataFrame([dict(id=self.r["STATION"], ICAO="ABCD", LAT=30., LON=20.,
            **{"ELEV(M)": 1700.}, BEGIN=20250101, END=20250828)])

    def frame(self):
        d = pd.DataFrame(dict(STATION=[self.r["GHCN_ID"]] * 2, Year=["2025"] * 2,
            time=pd.to_datetime(["2025-01-01T00:00Z", "2025-01-02T00:00Z"], utc=True),
            LATITUDE=[30.] * 2, LONGITUDE=[20.] * 2, ELEVATION=[1700.] * 2))
        for v in ["visibility"] + WX:
            d[v] = ""
            for suffix in ("_Source_Station_ID", "_Source_Code", "_Report_Type", "_Quality_Code"):
                d[v + suffix] = ""
        for v, value in [("visibility", ".4"), ("pres_wx_MW1", "FG:45")]:
            d[v] = value
            d[v + "_Source_Station_ID"] = "WMO-12345"
            d[v + "_Source_Code"] = "220"
            d[v + "_Report_Type"] = "FM12"
            d[v + "_Quality_Code"] = "1"
        return d

    def reference_frame(self, high=40, low=0, failed_high=0):
        rows = []
        for i in range(high + low):
            band = 2 if i < high else 0
            failure = i < failed_high
            rows.append(dict(STATION=f"{i:011d}", GHCN_ID=f"XXM{i:08d}",
                LONGITUDE=float(i), LATITUDE=20., ELEVATION=1600. if band == 2 else 100.,
                zone=str(i % 5), block=str(i), band=band, status="failed" if failure else "ok",
                downloaded=not failure, ref_n=100, ref_known=0 if failure else 70,
                ref_fog=0 if failure else 10, ref_months=0 if failure else 10, ref_ok=not failure,
                sample_n=40, sample_known=0 if failure else 20, sample_fog=0 if failure else 2))
        d = pd.DataFrame(rows)
        plan = d[["STATION", "GHCN_ID", "LONGITUDE", "LATITUDE", "ELEVATION", "zone", "block", "band"]].copy()
        return d, plan

    def test_unrestricted_bounds_use_all_nominal_hours(self):
        self.assertEqual(frequency_bounds(100, 70, 10), (.1, .4))
        self.assertEqual(frequency_bounds(100, 0, 0), (0., 1.))
        self.assertEqual(frequency_bounds(100, 100, 10), (.1, .1))
        for bad in ((10, 11, 1), (10, 2, 3), (10, 2, -1)):
            with self.assertRaises(ValueError):
                frequency_bounds(*bad)

    def test_year_specific_alias_does_not_require_2024_existence(self):
        aliases = aliases_for_year(self.r, self.meta, self.hist, 2025)
        self.assertEqual(aliases, {"WMO-12345": "WMO", "ICAO-ABCD": "ICAO"})
        self.assertEqual(aliases_for_year(self.r, self.meta, self.hist, 2024), {})
        old = self.hist.assign(BEGIN=20000101, END=20241231)
        self.assertEqual(aliases_for_year(self.r, self.meta, old, 2025), {})
        moved = self.meta.assign(ELEVATION="2000")
        self.assertEqual(aliases_for_year(self.r, moved, self.hist, 2025), {})

    def test_alias_requires_unique_successor_identity(self):
        extra = self.meta.copy()
        extra["GHCN_ID"] = "XXM00054321"
        duplicate = pd.concat([self.meta, extra], ignore_index=True)
        self.assertEqual(aliases_for_year(self.r, duplicate, self.hist), {})

    def test_calendar_is_192_slots_and_48_excluded_dates(self):
        h = schedule()
        self.assertEqual(len(h), 192)
        self.assertEqual(len(h.normalize().unique()), 48)
        p = dict(sites=[dict(id=self.r["STATION"], LON=20., LAT=30., **{"ELEV(M)": 1700.},
                            block=self.r["block"], zone=self.r["zone"], band=2)])
        q = query_frame(p)
        self.assertTrue(q.fog.isna().all())
        self.assertTrue(q.slot.isin(h).all())
        self.assertTrue(q.nominal_illumination.eq("night").all())

    def test_sample_and_dense_reference_do_not_share_sampled_dates(self):
        d = self.frame()
        q = pd.DataFrame({"slot": pd.to_datetime(["2025-01-01T00:00Z"], utc=True)})
        metrics, hourly, sources, tokens, reasons = station_reference(self.r, d, q, {"WMO-12345": "WMO"})
        self.assertEqual(metrics["sample_fog"], 1)
        self.assertEqual(metrics["ref_fog"], 1)
        self.assertEqual(metrics["ref_known"], 1)
        first = hourly[hourly.slot.eq(pd.Timestamp("2025-01-01T00:00Z"))].iloc[0]
        second = hourly[hourly.slot.eq(pd.Timestamp("2025-01-02T00:00Z"))].iloc[0]
        self.assertTrue(first.sampled)
        self.assertFalse(first.reference)
        self.assertTrue(second.reference)
        self.assertEqual(len(hourly), 8760)
        self.assertEqual(sum(r["count"] for r in reasons if r["scope"] == "reference_hours"), metrics["ref_n"])
        d.loc[1, "visibility_Source_Code"] = "999"
        m, h, _, _, diagnostic = station_reference(self.r, d, q, {"WMO-12345": "WMO"})
        self.assertEqual(m["ref_known"], 0)
        self.assertEqual(m["raw_source999_visibility"], 1)
        self.assertTrue(any(r["reason"] == "unsupported_visibility_source" for r in diagnostic))

    def test_failed_file_keeps_its_nominal_hour_denominator(self):
        q = pd.DataFrame({"slot": pd.to_datetime(["2025-01-01T00:00Z"], utc=True)})
        m = failed_station(self.r, q, FileNotFoundError("404"))
        self.assertEqual(m["status"], "failed")
        self.assertFalse(m["ref_ok"])
        self.assertGreater(m["ref_n"], 0)
        self.assertEqual((m["ref_known"], m["ref_fog"]), (0, 0))
        self.assertEqual((m["ref_lower"], m["ref_upper"]), (0., 1.))
        self.assertEqual(m["sample_n"], 1)

    def test_gate_keeps_failed_sites_and_applies_high_retrieval(self):
        d, p = self.reference_frame(high=40, failed_high=8)
        report = support_report(d, p)
        self.assertTrue(report["gate"])
        self.assertEqual(report["planned"], 40)
        self.assertEqual(report["dense_high1500"], 32)
        self.assertEqual(report["high_retrieval_fraction"], .8)
        d, p = self.reference_frame(high=40, low=100, failed_high=9)
        report = support_report(d, p)
        self.assertTrue(report["checks"]["overall_retrieval"])
        self.assertTrue(report["checks"]["high_sites"])
        self.assertFalse(report["checks"]["high_retrieval"])
        self.assertFalse(report["gate"])
        with self.assertRaisesRegex(ValueError, "denominator"):
            support_report(d.iloc[1:], p)

    def test_gate_rejects_inconsistent_or_insufficient_dense_support(self):
        d, p = self.reference_frame(high=30)
        d.loc[0, "ref_months"] = 9
        with self.assertRaisesRegex(ValueError, "coverage gate"):
            support_report(d, p)
        d.loc[0, "ref_ok"] = False
        report = support_report(d, p)
        self.assertEqual(report["dense_high1500"], 29)
        self.assertFalse(report["gate"])
        d, p = self.reference_frame(high=30)
        d["ref_fog"] = 0
        self.assertFalse(support_report(d, p)["checks"]["high_positive_sites"])

    def test_tampered_inputs_cannot_reach_observation_acquisition(self):
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            changed = root / "plan.json"
            changed.write_text('{"year": 2025, "sites": []}')
            for key in ("plan", "metadata", "history"):
                with self.subTest(key=key), self.assertRaisesRegex(ValueError, "hash mismatch"):
                    verified_bytes(changed, key)
            with patch("scripts.physics_ml_ghcnh_temporal_reference.freeze_download") as download:
                with self.assertRaisesRegex(ValueError, "hash mismatch: plan"):
                    acquire(root, 0, root / "out")
                download.assert_not_called()

    def test_missing_or_changed_declaration_is_not_implicitly_defaulted(self):
        validate_declared_gates(dict(GATES))
        missing = dict(GATES)
        missing.pop("primary_high_retrieval_fraction")
        changed = dict(GATES, retrieval_fraction=.7)
        for declared in (None, {}, missing, changed, dict(GATES, undeclared_gate=True)):
            with self.subTest(declared=declared), self.assertRaisesRegex(ValueError, "gate declaration"):
                validate_declared_gates(declared)


if __name__ == "__main__":
    unittest.main()
