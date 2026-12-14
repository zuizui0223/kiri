"""Calendar matching must stay independent of whether source labels are convenient."""

import copy
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from kiri import mci
from scripts.mci_external_sample import (
    FROZEN_PROTOCOL_SHA256, load_protocol, match_slots, prepare_scans, run, sample,
    source_labels,
)


PROTOCOL_PATH = Path(__file__).resolve().parents[1] / "config/mci_external_validation_protocol.json"


def protocol():
    return json.loads(PROTOCOL_PATH.read_text())


def scan(time, row_id, flag="no", mean=2000.0, maximum=3000.0, duration=360.0):
    time = pd.Timestamp(time)
    time = time.tz_localize("UTC") if time.tz is None else time.tz_convert("UTC")
    return {
        "source_row_id": row_id, "time_utc": time,
        "interval_start_utc": time - pd.Timedelta(minutes=3),
        "interval_end_utc": time + pd.Timedelta(minutes=3),
        "interval_duration_s": duration, "source_cloud_flag": flag,
        "visibility_mean_m": mean, "visibility_max_m": maximum,
        "temperature_c": -2.0, "fm120_finite_bins": 0, "fm120_positive_bins": 0,
        "unmodified_source_field": "preserve me",
    }


def expanded(rows, center):
    center = pd.Timestamp(center)
    return pd.DataFrame([
        scan(center - pd.Timedelta(days=3), 900000),
        *rows,
        scan(center + pd.Timedelta(days=3), 900001),
    ])


class TestExternalMatching(unittest.TestCase):
    def test_nearest_unknown_is_kept_even_if_a_known_label_is_nearby(self):
        target = pd.Timestamp("2017-06-01T12:00:00Z")
        data = expanded([
            scan(target - pd.Timedelta(minutes=1), 22, flag=None, mean=np.nan),
            scan(target + pd.Timedelta(minutes=2), 7),
        ], target)
        data["time_utc"] = data.time_utc.astype("datetime64[us, UTC]")
        before = match_slots(prepare_scans(data), pd.DatetimeIndex([target]), 10)
        self.assertEqual(before.source_row_id.iloc[0], 22)
        changed = data.copy()
        changed["source_cloud_flag"] = "yes"
        changed["visibility_mean_m"] = 1.0
        changed["visibility_max_m"] = 1.0
        changed["fm120_positive_bins"] = 27
        after = match_slots(prepare_scans(changed), pd.DatetimeIndex([target]), 10)
        pd.testing.assert_frame_equal(before, after)

    def test_equidistant_scans_choose_earlier_time_before_lower_row_id(self):
        target = pd.Timestamp("2017-06-01T12:00:00Z")
        data = expanded([
            scan(target + pd.Timedelta(minutes=5), 1),
            scan(target - pd.Timedelta(minutes=5), 500),
        ], target)
        matched = match_slots(prepare_scans(data), pd.DatetimeIndex([target]), 10)
        self.assertEqual(matched.source_row_id.iloc[0], 500)
        self.assertEqual(matched.offset_minutes.iloc[0], -5.0)

    def test_tolerance_is_inclusive_but_does_not_round_extra_seconds_down(self):
        a = pd.Timestamp("2017-06-01T12:00:00Z")
        b = a + pd.Timedelta(days=1)
        data = expanded([
            scan(a + pd.Timedelta(minutes=10), 1),
            scan(b + pd.Timedelta(minutes=10, seconds=1), 2),
        ], a)
        matched = match_slots(prepare_scans(data), pd.DatetimeIndex([a, b]), 10)
        self.assertEqual(matched.status.tolist(), ["matched", "unmatched"])
        self.assertEqual(matched.source_row_id.iloc[0], 1)
        self.assertTrue(pd.isna(matched.source_row_id.iloc[1]))
        self.assertTrue(pd.isna(matched.time.iloc[1]))

    def test_outside_release_is_not_matched_even_with_a_large_tolerance(self):
        target = pd.Timestamp("2017-06-01T12:00:00Z")
        data = prepare_scans(pd.DataFrame([scan(target, 1)]))
        matched = match_slots(data, pd.DatetimeIndex([target - pd.Timedelta(hours=1)]), 120)
        self.assertEqual(matched.status.iloc[0], "outside_release")
        self.assertTrue(pd.isna(matched.source_row_id.iloc[0]))

    def test_duplicate_ids_or_equivalent_timestamp_keys_are_rejected(self):
        for data, message in [
            ([scan("2017-01-01T00:00:00Z", 1), scan("2017-01-01T01:00:00Z", 1)], "source_row_id"),
            ([scan("2017-01-01T00:00:00Z", 1), scan("2017-01-01T01:00:00+01:00", 2)], "midpoint"),
        ]:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                prepare_scans(pd.DataFrame(data))


class TestExternalLabels(unittest.TestCase):
    def test_missing_invalid_inconsistent_labels_never_become_negatives(self):
        base = scan("2017-01-01T12:00:00Z", 1)
        cases = [
            {"source_cloud_flag": None}, {"source_cloud_flag": "unknown"},
            {"visibility_mean_m": np.nan}, {"visibility_mean_m": np.inf},
            {"visibility_mean_m": -1.0}, {"interval_duration_s": 299.0},
            {"interval_duration_s": 421.0}, {"source_cloud_flag": "no", "visibility_mean_m": 999.0},
            {"source_cloud_flag": "yes", "visibility_mean_m": 1000.0},
        ]
        for changes in cases:
            with self.subTest(changes=changes):
                labels = source_labels(pd.Series({**base, **changes}), protocol()["sampling"])
                self.assertTrue(np.isnan(labels["y"]))
                self.assertTrue(np.isnan(labels["y_strict"]))

    def test_strict_positive_ambiguity_is_unknown_and_no_stays_zero(self):
        yes = pd.Series(scan("2017-01-01T12:00:00Z", 1, flag="yes", mean=500.0, maximum=1000.0))
        labels = source_labels(yes, protocol()["sampling"])
        self.assertEqual(labels["y"], 1.0)
        self.assertTrue(np.isnan(labels["y_strict"]))
        yes["visibility_max_m"] = 999.9
        self.assertEqual(source_labels(yes, protocol()["sampling"])["y_strict"], 1.0)
        no = pd.Series(scan("2017-01-01T12:00:00Z", 2, maximum=np.nan))
        self.assertEqual(source_labels(no, protocol()["sampling"])["y_strict"], 0.0)
        no["fm120_positive_bins"] = 27
        self.assertEqual(source_labels(no, protocol()["sampling"])["y"], 0.0)

    def test_matched_unknowns_and_actual_time_and_original_fields_survive(self):
        target = mci.slots([2017])[0].tz_localize("UTC")
        data = expanded([
            scan(target + pd.Timedelta(minutes=4), 5, flag=None, mean=np.nan),
            scan(target + pd.Timedelta(minutes=5), 6),
        ], target)
        observed, coverage, summary = sample(data, protocol())
        row = observed.loc[observed.slot.eq(target)].iloc[0]
        self.assertEqual(row.source_row_id, 5)
        self.assertTrue(pd.isna(row.y))
        self.assertTrue(pd.isna(row.y_strict))
        self.assertEqual(row.time, target + pd.Timedelta(minutes=4))
        self.assertEqual(row.time_utc, row.time)
        self.assertEqual(row.offset_minutes, 4.0)
        self.assertEqual(row.unmodified_source_field, "preserve me")
        self.assertEqual(row.observed_temperature_c, -2.0)
        self.assertEqual(row.is_day, bool(mci.solar_elevation(target, 11.88668, 78.90715) > 0))
        self.assertEqual(coverage.loc[coverage.slot.eq(target), "status"].iloc[0], "unknown")
        self.assertEqual(len(observed), summary["matched_scans"])


class TestExternalCalendar(unittest.TestCase):
    def test_all_four_calendar_years_are_reported_including_unobserved_slots(self):
        data = pd.DataFrame([
            scan("2017-01-01T00:00:00Z", 0), scan("2017-12-31T23:59:00Z", 1),
        ])
        observed, coverage, summary = sample(data, protocol())
        self.assertEqual(len(coverage), 1536)
        self.assertEqual(coverage.groupby("year").size().to_dict(), {2015: 384, 2016: 384, 2017: 384, 2018: 384})
        self.assertEqual(summary["within_release_slots"], 384)
        self.assertEqual(summary["outside_release_slots"], 1152)
        self.assertEqual(summary["unmatched_slots"], 384)
        self.assertEqual(len(observed), 0)
        self.assertEqual(summary["known_labels"], 0)
        self.assertEqual(summary["positive_labels"], 0)
        self.assertTrue(coverage.y.isna().all())
        self.assertTrue(coverage.source_row_id.isna().all())
        self.assertTrue(coverage.time.isna().all())
        self.assertEqual([row["year"] for row in summary["per_year"] if row["role"] == "primary"], [2017])

    def test_output_provenance_and_frozen_protocol_guard(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = pd.DataFrame([
                scan("2017-01-01T00:00:00Z", 0), scan("2017-12-31T23:59:00Z", 1),
            ])
            data.to_csv(root / "input.csv", index=False)
            summary = run(root / "input.csv", PROTOCOL_PATH, root / "output")
            self.assertEqual(summary["protocol_sha256"], FROZEN_PROTOCOL_SHA256)
            self.assertEqual(len(summary["normalized_input_sha256"]), 64)
            self.assertEqual(len(pd.read_csv(root / "output/sampling_coverage.csv")), 1536)
            self.assertEqual(len(pd.read_csv(root / "output/observations.csv")), 0)
            changed = copy.deepcopy(protocol())
            changed["sampling"]["max_midpoint_offset_minutes"] = 30
            (root / "changed.json").write_text(json.dumps(changed))
            with self.assertRaisesRegex(ValueError, "frozen"):
                load_protocol(root / "changed.json")


if __name__ == "__main__":
    unittest.main()
