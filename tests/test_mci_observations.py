"""Observation semantics and sampling risks for the MCI calibration pilot."""
import unittest

import numpy as np
import pandas as pd

from kiri.mci_observations import (
    build_coverage,
    classify_fog,
    normalise_observations,
    parse_precipitation,
    parse_temperature,
    parse_visibility,
    parse_weather,
    select_station_candidates,
)


def record(time="2015-06-01T03:00:00", **kwargs):
    row = dict(STATION="06730099999", DATE=time, LATITUDE="46.550", LONGITUDE="7.983",
               ELEVATION="3576", NAME="JUNGFRAUJOCH", REPORT_TYPE="FM-12", SOURCE="4",
               VIS="010000,1,N,1", TMP="-0012,1", DEW="-0020,1", MW1="00,1")
    row.update(kwargs)
    return row


class TestMCILabelSemantics(unittest.TestCase):
    def test_missing_weather_is_not_negative_even_with_good_visibility(self):
        label = classify_fog(10000, [], [])
        self.assertTrue(pd.isna(label.y))
        self.assertEqual(label.reason, "missing_present_weather")

    def test_manual_and_automated_codes_are_different(self):
        self.assertTrue(pd.isna(classify_fog(400, [30], []).y))  # manual dust storm
        self.assertEqual(classify_fog(400, [], [30]).y, 1)  # automated current fog
        self.assertTrue(pd.isna(classify_fog(400, [20], []).y))
        self.assertTrue(pd.isna(classify_fog(400, [], [20]).y))  # fog only in past hour

    def test_current_fog_with_rain_is_retained(self):
        self.assertEqual(classify_fog(400, [45, 61], []).y, 1)
        self.assertEqual(classify_fog(400, [], [30, 60]).y, 1)

    def test_recent_distant_shallow_and_patchy_are_unknown(self):
        for mw in (11, 12, 28, 40, 41):
            with self.subTest(mw=mw):
                self.assertTrue(pd.isna(classify_fog(400, [mw], []).y))
        self.assertTrue(pd.isna(classify_fog(400, [], [31]).y))

    def test_conflicting_visibility_or_weather_is_unknown(self):
        self.assertTrue(pd.isna(classify_fog(10000, [45], []).y))
        self.assertTrue(pd.isna(classify_fog(400, [45, 0], []).y))

    def test_low_visibility_without_fog_is_not_cloud_truth(self):
        for mw in (4, 6, 38, 61, 75):
            self.assertTrue(pd.isna(classify_fog(400, [mw], []).y))

    def test_negative_requires_explicit_weather_and_visible_threshold(self):
        self.assertEqual(classify_fog(10000, [0], []).y, 0)
        self.assertEqual(classify_fog(1000, [10], []).y, 0)  # strict meteorological fog target
        self.assertTrue(pd.isna(classify_fog(10000, [0], [], weather_qc_rejected=True).y))

    def test_qc_and_missing_sentinels(self):
        self.assertTrue(np.isnan(parse_visibility("000500,3,N,1").value))
        self.assertTrue(np.isnan(parse_visibility("999999,1,N,1").value))
        self.assertEqual(parse_visibility("000500,1,N,1").value, 500)
        self.assertEqual(parse_weather("45,1").value, 45)
        self.assertIsNone(parse_weather("45,2").value)
        self.assertTrue(parse_weather("45,2").rejected)
        self.assertIsNone(parse_weather("99,9").value)
        self.assertTrue(parse_weather("99,9").reported)
        self.assertTrue(parse_weather("99,9").rejected)
        self.assertFalse(parse_weather("").reported)

    def test_weather_99_is_present_weather_and_still_requires_qc(self):
        # NOAA ISD pp. 33/107: AW99 tornado; MW99 heavy thunderstorm with hail.
        for table in ("MW", "AW"):
            with self.subTest(table=table):
                accepted = parse_weather("99,1", code_table=table)
                self.assertEqual(accepted.value, 99)
                self.assertTrue(accepted.reported)
                self.assertFalse(accepted.rejected)
                rejected = parse_weather("99,3", code_table=table)
                self.assertIsNone(rejected.value)
                self.assertTrue(rejected.reported)
                self.assertTrue(rejected.rejected)
                self.assertFalse(parse_weather(None, code_table=table).reported)
                # The caller's strict QC policy remains effective for all codes.
                self.assertTrue(parse_weather("99,0", {"1", "5"}, code_table=table).rejected)

    def test_automated_code_gaps_are_not_manual_weather_codes(self):
        # Gaps in the published AW table, not station/year-dependent exclusions.
        undefined_aw = (6, 8, 9, 13, 14, 15, 16, 17, 19, 36, 37, 38,
                        39, 49, 59, 69, 79, 88, 97, 98)
        for code in undefined_aw:
            with self.subTest(code=code):
                aw = parse_weather(f"{code:02d},1", code_table="AW")
                self.assertIsNone(aw.value)
                self.assertTrue(aw.reported)
                self.assertTrue(aw.rejected)
                self.assertEqual(parse_weather(f"{code:02d},1", code_table="MW").value, code)
        for code in (0, 7, 10, 12, 18, 20, 29, 30, 35, 40, 48, 50, 58,
                     60, 68, 70, 78, 80, 87, 89, 90, 96, 99):
            with self.subTest(defined_aw=code):
                self.assertEqual(parse_weather(f"{code:02d},1", code_table="AW").value, code)
        with self.assertRaises(ValueError):
            parse_weather("45,1", code_table="unknown")

    def test_temperature_scaling_and_missing(self):
        self.assertAlmostEqual(parse_temperature("-0012,1").value, -1.2)
        self.assertTrue(np.isnan(parse_temperature("+9999,1").value))

    def test_precipitation_never_divides_long_accumulation_into_hours(self):
        self.assertAlmostEqual(parse_precipitation(["01,0015,9,1"]).value, 1.5)
        self.assertTrue(np.isnan(parse_precipitation(["06,0015,9,1"]).value))
        self.assertTrue(np.isnan(parse_precipitation(["01,0000,2,1"]).value))
        self.assertTrue(parse_precipitation(["01,0000,2,1"]).trace)
        self.assertTrue(np.isnan(parse_precipitation(["01,0000,9,3"]).value))


class TestMCIRoutineSampling(unittest.TestCase):
    def test_special_reports_do_not_inflate_fog_or_duplicate_slots(self):
        rows = [record(), record(),
                record(REPORT_TYPE="FM-16", VIS="000300,1,N,1", MW1="45,1"),
                record("2015-06-01T05:58:00", REPORT_TYPE="FM-15", VIS="000400,1,N,1", MW1="45,1")]
        obs, audit = normalise_observations(pd.DataFrame(rows), region="Alps", years=[2015])
        self.assertEqual(len(obs), 2)
        self.assertEqual(obs.y.tolist(), [0, 1])
        self.assertEqual(obs.slot.dt.hour.tolist(), [3, 6])
        self.assertEqual(obs.iloc[1].time.minute, 58)
        self.assertEqual(obs.iloc[1].offset_minutes, 2)
        self.assertEqual(audit["excluded_nonroutine_rows"], 1)
        self.assertEqual(audit["duplicate_timestamp_rows"], 1)
        self.assertTrue((obs.station_id == "06730099999").all())

    def test_exact_duplicate_conflict_is_not_hidden_by_row_order(self):
        rows = [record(), record(VIS="000400,1,N,1", MW1="45,1")]
        for order in (rows, rows[::-1]):
            obs, _ = normalise_observations(pd.DataFrame(order), region="Alps", years=[2015])
            self.assertEqual(len(obs), 1)
            self.assertTrue(pd.isna(obs.iloc[0].y))
            self.assertEqual(obs.iloc[0].label_reason, "duplicate_timestamp_label_conflict")

    def test_missing_and_bad_weather_survive_as_unknown(self):
        rows = [record(MW1=""), record("2015-06-01T06:00:00", MW1="45,3")]
        obs, _ = normalise_observations(pd.DataFrame(rows), region="Alps", years=[2015])
        self.assertEqual(len(obs), 2)
        self.assertEqual(obs.y.notna().sum(), 0)
        self.assertEqual(obs.weather_qc_rejected.tolist(), [False, True])

    def test_normalisation_preserves_code_table_semantics_and_raw_evidence(self):
        rows = [
            record("2015-06-01T00:00:00", MW1="99,1"),
            record("2015-06-01T03:00:00", MW1="", AW1="99,1"),
            record("2015-06-01T06:00:00", MW1="", AW1="99,1", VIS="000400,1,N,1"),
            record("2015-06-01T09:00:00", MW1="", AW1="49,1"),
            record("2015-06-01T12:00:00", MW1="", AW1="45,1", VIS="000400,1,N,1"),
            record("2015-06-01T15:00:00", MW1="", AW1="30,1", VIS="000400,1,N,1"),
            record("2015-06-01T18:00:00", MW1="49,1", VIS="000400,1,N,1"),
            record("2015-06-01T21:00:00", MW1="00,1", AW1="49,1"),
        ]
        obs, audit = normalise_observations(pd.DataFrame(rows), region="Alps", years=[2015])
        self.assertEqual(obs.iloc[:2].y.tolist(), [0, 0])
        self.assertTrue(obs.iloc[[2, 3, 4, 7]].y.isna().all())
        self.assertEqual(obs.iloc[5:7].y.tolist(), [1, 1])
        self.assertEqual(obs.iloc[0].manual_weather_codes, "99")
        self.assertEqual(obs.iloc[1].automated_weather_codes, "99")
        invalid = obs.iloc[3]
        self.assertEqual(invalid.automated_weather_raw, "AW1=49,1")
        self.assertEqual(invalid.automated_weather_codes, "")
        self.assertTrue(invalid.weather_reported)
        self.assertTrue(invalid.weather_qc_rejected)
        self.assertFalse(invalid.weather_code_available)
        self.assertEqual(invalid.label_reason, "rejected_present_weather")
        self.assertEqual(obs.iloc[7].label_reason, "rejected_present_weather")
        self.assertEqual(audit["positive_rows"], 2)
        self.assertEqual(audit["negative_rows"], 2)
        self.assertEqual(audit["unknown_rows"], 4)

    def test_three_hour_grid_and_year_boundary_are_explicit(self):
        rows = [record("2015-01-01T00:31:00"), record("2015-06-01T04:00:00"),
                record("2015-12-31T23:55:00"), record("2015-01-01T02:40:00")]
        obs, _ = normalise_observations(pd.DataFrame(rows), region="Alps", years=[2015])
        self.assertEqual(len(obs), 1)
        self.assertEqual(obs.iloc[0].slot, pd.Timestamp("2015-01-01T03:00:00Z"))

    def test_coverage_uses_all_slots_not_only_labelled_observations(self):
        rows = [record("2020-01-01T00:00:00"), record("2020-01-01T03:00:00", MW1="")]
        obs, _ = normalise_observations(pd.DataFrame(rows), region="Alps", years=[2020])
        stations = pd.DataFrame([dict(station_id="06730099999", station_name="JUNGFRAUJOCH",
                                      region="Alps", latitude=46.55, longitude=7.983,
                                      elevation_m=3576, begin="1935-01-01", end="2025-08-24")])
        cov = build_coverage(obs, stations, [2020])
        self.assertEqual(cov.expected_slots.sum(), 366 * 8)
        self.assertEqual(cov.observed_slots.sum(), 2)
        self.assertEqual(cov.labelled_slots.sum(), 1)
        self.assertEqual(cov.unknown_slots.sum(), 1)
        self.assertEqual(cov.no_observation_slots.sum(), 366 * 8 - 2)
        self.assertEqual(set(cov.diel), {"day", "night"})


class TestMCIMetadataInventory(unittest.TestCase):
    def test_selection_uses_metadata_and_retains_unsupported_regions(self):
        history = pd.DataFrame([
            {"USAF": "067300", "WBAN": "99999", "STATION NAME": "A", "LAT": "46.55", "LON": "7.98",
             "ELEV(M)": "3576", "BEGIN": "19350101", "END": "20250824"},
            {"USAF": "067301", "WBAN": "99999", "STATION NAME": "A AUTO", "LAT": "46.55", "LON": "7.98",
             "ELEV(M)": "3575", "BEGIN": "20010101", "END": "20250824"},
            {"USAF": "067302", "WBAN": "99999", "STATION NAME": "LOW", "LAT": "46.50", "LON": "7.70",
             "ELEV(M)": "400", "BEGIN": "19350101", "END": "20250824"},
        ])
        regions = [dict(name="Alps", bbox=[5, 44, 16.5, 48.5], min_elevation_m=1000, role="pilot"),
                   dict(name="Maui", bbox=[-157, 20, -155, 22], min_elevation_m=300, role="pilot")]
        candidates, report = select_station_candidates(history, regions, [1995, 2015], max_per_region=3)
        selected = candidates[candidates.selected]
        self.assertEqual(selected.station_id.tolist(), ["06730099999"])
        self.assertEqual(len(candidates), 2)
        self.assertEqual(candidates.station_group.nunique(), 1)
        self.assertEqual(report[1]["status"], "unsupported_no_metadata_candidate")


if __name__ == "__main__":
    unittest.main()
