import unittest

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from scripts.physics_ml_ghcnh_documented_codes import (
    AW_TOKENS, MW_TOKENS, EXCLUDED_99, INVALID_TOKEN,
    documented_candidate, prepare_documented_fields, quality_accepted,
    validate_archive_identity, weather_token,
)
from scripts.physics_ml_ghcnh_report_bridge import WX


class DocumentedCodesTest(unittest.TestCase):
    def setUp(self):
        self.r = dict(STATION="12345099999", GHCN_ID="XXM00012345",
                      LATITUDE=30., LONGITUDE=20., ELEVATION=1700.)
        self.aliases = {"WMO-12345": "WMO", "ICAO-ABCD": "ICAO"}

    def frame(self, source="220", quality="1", token="FG:45", year=2024):
        source_id = {"220": "WMO-12345", "223": "ICAO-ABCD",
                     "343": "123450-99999", "999": "WMO-12345"}[source]
        d = pd.DataFrame(dict(
            STATION=[self.r["GHCN_ID"]], Year=[str(year)],
            time=pd.to_datetime([f"{year}-01-01T01:00Z"], utc=True),
            LATITUDE=[30.], LONGITUDE=[20.], ELEVATION=[1700.]))
        for v in ["visibility"] + WX:
            d[v] = ""
            for suffix in ("_Source_Station_ID", "_Source_Code", "_Report_Type", "_Quality_Code"):
                d[v + suffix] = ""
        for v, value in [("visibility", ".4"), ("pres_wx_MW1", token)]:
            d[v] = value
            d[v + "_Source_Station_ID"] = source_id
            d[v + "_Source_Code"] = source
            d[v + "_Report_Type"] = "FM12"
            d[v + "_Quality_Code"] = quality
        return d

    def test_family_specific_documented_tokens(self):
        self.assertEqual(weather_token("FG:45", "MW"), "45")
        self.assertEqual(weather_token("FG:30", "AW"), "30")
        self.assertEqual(weather_token("TS-HAIL:93", "AW"), "93")
        self.assertEqual(weather_token("TS+HAIL:96", "AW"), "96")
        self.assertEqual(weather_token("00", "MW"), "0")
        self.assertEqual(weather_token("41", "AW"), "41")
        for value, family in [("FG:00", "MW"), ("FG:30", "MW"),
                              ("FG:45", "AW"), ("FZFG:2", "MW"),
                              ("45", "MW"), ("FG:45.0", "MW"),
                              ("FG:45:30", "MW"), ("UNKNOWN:12", "MW")]:
            with self.subTest(value=value, family=family):
                self.assertEqual(weather_token(value, family), INVALID_TOKEN)
        with self.assertRaises(ValueError):
            weather_token("FG:2", "AU")

    def test_documented_99_remains_excluded_by_legacy_policy(self):
        self.assertIn("TS:99", MW_TOKENS)
        self.assertIn("+FC:99", AW_TOKENS)
        self.assertEqual(weather_token("TS:99", "MW"), EXCLUDED_99)
        self.assertEqual(weather_token("+FC:99", "AW"), EXCLUDED_99)
        self.assertEqual(weather_token("99", "MW"), INVALID_TOKEN)

    def test_blank_and_invalid_are_not_interchangeable(self):
        self.assertEqual(weather_token("", "MW"), "")
        self.assertEqual(weather_token("   ", "MW"), "")
        for value in (None, np.nan, pd.NA, "not a weather code"):
            self.assertEqual(weather_token(value, "MW"), INVALID_TOKEN)
        d = self.frame(token="")
        d["visibility"] = "8"
        self.assertEqual(documented_candidate(d, self.r, self.aliases).fog_candidate.iloc[0], 0.)
        d["pres_wx_MW1"] = "FG:00"
        self.assertTrue(np.isnan(documented_candidate(d, self.r, self.aliases).fog_candidate.iloc[0]))

    def test_source_220_removed_is_not_source_343_passed(self):
        for source, expected in [("220", False), ("223", False), ("343", True)]:
            with self.subTest(source=source):
                self.assertEqual(quality_accepted(source, "5"), expected)
                out = documented_candidate(self.frame(source, "5"), self.r, self.aliases)
                if expected:
                    self.assertEqual(out.fog_candidate.iloc[0], 1.)
                else:
                    self.assertTrue(np.isnan(out.fog_candidate.iloc[0]))
                    self.assertTrue(np.isnan(out.visibility_m.iloc[0]))
        for source in ("220", "223"):
            for qc in ("", "0", "2", "3", "4", "5", "9"):
                self.assertFalse(quality_accepted(source, qc))
        for qc in ("0", "1", "4", "5"):
            self.assertTrue(quality_accepted("343", qc))

    def test_weather_qc_is_checked_separately_from_visibility(self):
        for source, expected in [("220", False), ("343", True)]:
            d = self.frame(source)
            d["pres_wx_MW1_Quality_Code"] = "5"
            out = documented_candidate(d, self.r, self.aliases)
            self.assertEqual(out.visibility_m.iloc[0], 400.)
            self.assertEqual(pd.notna(out.fog_candidate.iloc[0]), expected)

    def test_unknown_sources_do_not_inherit_qc(self):
        for qc in ("", "0", "1", "4", "5"):
            self.assertFalse(quality_accepted("999", qc))
        self.assertTrue(documented_candidate(self.frame("999"), self.r, self.aliases).empty)

    def test_au_and_original_frame_are_unchanged(self):
        d = self.frame()
        d["pres_wx_AU1"] = "FZFG:2"
        d["pres_wx_AU1_Quality_Code"] = "5"
        before = d.copy(deep=True)
        q = prepare_documented_fields(d)
        assert_frame_equal(d, before)
        self.assertEqual(q.pres_wx_MW1.iloc[0], "45")
        self.assertEqual(q.pres_wx_AU1.iloc[0], "FZFG:2")
        self.assertEqual(q.pres_wx_AU1_Quality_Code.iloc[0], "5")
        self.assertEqual(documented_candidate(d, self.r, self.aliases).fog_candidate.iloc[0], 1.)
        d["pres_wx_MW1"] = ""
        self.assertTrue(np.isnan(documented_candidate(d, self.r, self.aliases).fog_candidate.iloc[0]))

    def test_actual_archive_identifier_is_required(self):
        d = self.frame()
        validate_archive_identity(d, self.r["GHCN_ID"], 2024)
        renamed = d.rename(columns={"STATION": "Station_ID"})
        validate_archive_identity(renamed, self.r["GHCN_ID"], 2024)
        d["GHCN_ID"] = self.r["GHCN_ID"]
        d["ISD_STATION"] = self.r["STATION"]
        with self.assertRaisesRegex(ValueError, "missing actual"):
            validate_archive_identity(d.drop(columns="STATION"), self.r["GHCN_ID"], 2024)
        d["Station_ID"] = "XXM00054321"
        with self.assertRaisesRegex(ValueError, "station mismatch"):
            validate_archive_identity(d, self.r["GHCN_ID"], 2024)
        with self.assertRaisesRegex(ValueError, "empty successor"):
            validate_archive_identity(d.iloc[:0], self.r["GHCN_ID"], 2024)

    def test_calendar_mismatch_rejected(self):
        d = self.frame()
        d["Year"] = "2025"
        with self.assertRaisesRegex(ValueError, "year mismatch"):
            validate_archive_identity(d, self.r["GHCN_ID"], 2024)
        d = self.frame()
        d["time"] = pd.to_datetime(["2025-01-01T00:00Z"], utc=True)
        with self.assertRaisesRegex(ValueError, "year mismatch"):
            validate_archive_identity(d, self.r["GHCN_ID"], 2024)

    def test_requested_year_and_rounded_boundary(self):
        d = self.frame(year=2025)
        self.assertEqual(documented_candidate(d, self.r, self.aliases, year=2025).fog_candidate.iloc[0], 1.)
        d = self.frame()
        d["time"] = pd.to_datetime(["2024-12-31T23:50Z"], utc=True)
        self.assertTrue(documented_candidate(d, self.r, self.aliases).empty)


if __name__ == "__main__":
    unittest.main()
