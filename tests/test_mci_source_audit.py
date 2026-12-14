"""Daily source flags must not become hourly truth or silently clear missing data."""
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile
import unittest

from scripts.mci_source_audit import (
    YEARS, build_daily, label_value, read_noaa, read_official, summarize,
    utc_time, verify_metadata,
)


def official_row(day="2005-01-01T00:00:00Z", value="1", station="JUN", present=True, inventory=True):
    return dict(station_abbr=station, noaa_station_id="06730099999" if station == "JUN" else "06680099999",
                day_start_utc=day, source_daily_row_present=str(present), fog_day=value,
                within_fog_inventory_period=str(inventory), source_sha256="a" * 64,
                fog_status="observed_fog_day" if value == "1" else "observed_nonfog_day" if value == "0" else "missing_fog_field")


def noaa_row(time="2005-01-01T00:00:00Z", value="", slot=None, station="06730099999"):
    year = utc_time(time).year
    return dict(station_id=station, time=time, slot=slot or time, y=value,
                source_key=f"{year}/{station}.csv", label_reason="fixture",
                label_scope="existing_sampled_proxy")


class TestSourceAudit(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def write_rows(self, name, rows):
        path = self.root / name
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        return path

    def audit(self, official_rows, noaa_rows, years=(2005,)):
        official, _, _ = read_official(self.write_rows("official.csv", official_rows), years)
        noaa, _, _ = read_noaa(self.write_rows("noaa.csv", noaa_rows), years)
        return build_daily(official, noaa, years)

    def select(self, rows, day="2005-01-01T00:00:00Z", station="JUN"):
        return next(r for r in rows if r["station_abbr"] == station and r["day_start_utc"] == day)

    def test_unknown_and_absent_are_separate_from_negative(self):
        rows = self.audit([official_row()], [noaa_row(), noaa_row("2005-01-01T03:00:00Z"), noaa_row("2005-01-01T06:00:00Z", "0")])
        day = self.select(rows)
        self.assertEqual((day["noaa_positive_records"], day["noaa_negative_records"], day["noaa_unknown_records"], day["noaa_absent_slots"]), (0, 1, 2, 5))
        self.assertEqual(day["noaa_sampled_support_status"], "some_sampled_negatives_with_unknown_or_absent")
        self.assertFalse(day["noaa_all_8_slots_known"])
        self.assertTrue(day["common_official_known_and_noaa_any_known_record"])

    def test_daily_positive_is_not_expanded_to_hourly_labels(self):
        rows = self.audit([official_row()], [noaa_row()])
        self.assertEqual(len(rows), 2 * 365)
        self.assertEqual(sum(r["official_fog_day"] == 1 for r in rows), 1)
        self.assertEqual(sum(r["noaa_positive_records"] for r in rows), 0)
        self.assertEqual(sum(r["noaa_records"] for r in rows), 1)
        self.assertNotIn("y", rows[0])
        self.assertNotIn("time", rows[0])
        self.assertEqual(self.select(rows)["noaa_sampled_support_status"], "reports_present_labels_unknown")

    def test_source_day_is_utc_not_timestamp_text_local_date(self):
        rows = self.audit([official_row("2005-01-02T00:00:00Z")], [noaa_row("2005-01-01T19:00:00-05:00", "1")])
        self.assertEqual(self.select(rows)["noaa_records"], 0)
        jan2 = self.select(rows, "2005-01-02T00:00:00Z")
        self.assertEqual(jan2["noaa_positive_records"], 1)
        self.assertEqual(jan2["official_fog_day"], 1)

    def test_eight_negative_samples_do_not_become_daily_no_fog_truth(self):
        rows = self.audit([official_row()], [noaa_row(f"2005-01-01T{hour:02d}:00:00Z", "0") for hour in range(0, 24, 3)])
        day = self.select(rows)
        self.assertEqual(day["noaa_sampled_support_status"], "eight_sampled_records_negative")
        self.assertTrue(day["official_fog_day_without_noaa_positive_record"])
        self.assertEqual(day["official_fog_day"], 1)
        self.assertNotIn("noaa_fog_day", day)
        summary = next(r for r in summarize(rows) if r["station_abbr"] == "JUN")
        self.assertEqual(summary["official_fog_days_with_all_8_sampled_noaa_records_negative"], 1)
        self.assertFalse(any("false_negative" in k or "contradiction" in k or "auc" in k for k in summary))

    def test_duplicate_official_and_noaa_keys_fail_closed(self):
        p = self.write_rows("dup_official.csv", [official_row(), official_row(value="0")])
        with self.assertRaisesRegex(ValueError, "Duplicate official"):
            read_official(p)
        p = self.write_rows("dup_noaa.csv", [noaa_row(value="1"), noaa_row(value="0")])
        with self.assertRaisesRegex(ValueError, "Duplicate NOAA"):
            read_noaa(p)

    def test_future_official_years_are_excluded_not_missing_noaa_negatives(self):
        official, counts, _ = read_official(self.write_rows("years_official.csv", [official_row(), official_row("2019-01-01T00:00:00Z")]))
        noaa, _, _ = read_noaa(self.write_rows("years_noaa.csv", [noaa_row(value="1")]))
        rows = build_daily(official, noaa)
        self.assertEqual(set(r["year"] for r in rows), set(YEARS))
        self.assertEqual(len(rows), 2920)
        self.assertEqual(counts["excluded_other_year_rows"], 1)

    def test_official_missing_does_not_hide_noaa_positive_or_create_common_known(self):
        rows = self.audit([official_row(value="", station="SAE", inventory=False)], [noaa_row(value="1", station="06680099999")])
        day = self.select(rows, station="SAE")
        self.assertIsNone(day["official_fog_day"])
        self.assertEqual(day["noaa_positive_records"], 1)
        self.assertFalse(day["official_known"])
        self.assertFalse(day["common_official_known_and_noaa_any_known_record"])
        summary = next(r for r in summarize(rows) if r["station_abbr"] == "SAE")
        self.assertEqual(summary["official_fog_days"], 0)
        self.assertEqual(summary["official_unknown_days_with_noaa_positive_record"], 1)

    def test_ambiguous_time_and_bad_labels_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "timezone"):
            utc_time("2005-01-01T00:00:00")
        for token in ("2", "nan", "-1"):
            with self.subTest(token=token), self.assertRaises(ValueError):
                label_value(token)
        p = self.write_rows("cross_day.csv", [noaa_row("2005-01-01T23:50:00Z", "1", "2005-01-02T00:00:00Z")])
        with self.assertRaisesRegex(ValueError, "source day differs"):
            read_noaa(p)

    def test_fixed_wigos_mapping_is_checked(self):
        p = self.root / "metadata.json"
        p.write_text(json.dumps([dict(station_abbr="JUN", noaa_station_id="06730099999", current_metadata={"station_wigos_id": "0-20000-0-99999"})]))
        with self.assertRaisesRegex(ValueError, "WIGOS"):
            verify_metadata(p, {"JUN": ["a" * 64]})


if __name__ == "__main__":
    unittest.main()
