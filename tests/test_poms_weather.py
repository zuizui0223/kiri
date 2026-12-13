import hashlib
import importlib
import unittest

import pandas as pd


SITE = {"station": "01234599999", "lat": 51.5, "lon": -1.25, "elevation": 80.0}


def record(date, **changes):
    row = dict(STATION=SITE["station"], DATE=date, LATITUDE="51.5000",
               LONGITUDE="-1.2500", ELEVATION="80.0", REPORT_TYPE="FM-15",
               VIS="010000,1,N,1", MW1="00,1")
    row.update(changes)
    return row


def raw_csv(rows):
    return pd.DataFrame(rows).to_csv(index=False).encode("utf-8")


class PoMSWeather(unittest.TestCase):
    def parse(self, rows):
        try:
            module = importlib.import_module("kiri.poms_weather")
        except ModuleNotFoundError:
            self.fail("PoMS station-year weather parser has not been implemented")
        return module.parse_station_year(raw_csv(rows), SITE, 2022)

    def test_hour_selection_preserves_unknown_and_uses_no_fog_preference(self):
        rows = [
            record("2022-06-01T10:00:00", VIS="000800,1,N,1", MW1="11,1"),
            record("2022-06-01T10:05:00"),
            record("2022-06-01T11:00:00", VIS="000800,1,N,1", MW1="45,1"),
            record("2022-06-01T12:00:00"),
            record("2022-06-01T13:28:00", VIS="000800,1,N,1", MW1="45,1"),
            record("2022-06-01T14:00:00", REPORT_TYPE="FM-16"),
            record("2021-12-31T12:00:00"),
        ]
        q, meta = self.parse(rows)
        self.assertEqual(list(q.index), list(pd.date_range("2022-06-01T10:00:00Z", periods=3, freq="h")))
        self.assertTrue(pd.isna(q.iloc[0]))
        self.assertEqual(q.iloc[1:].tolist(), [1.0, 0.0])
        self.assertFalse(q.index.has_duplicates)
        self.assertEqual(str(q.index.tz), "UTC")
        self.assertEqual(meta["raw_rows"], 7)
        self.assertEqual(meta["routine_hourly"], 3)
        self.assertEqual(meta["labelled"], 2)
        self.assertEqual(meta["positive"], 1)
        self.assertEqual(meta["bytes"], len(raw_csv(rows)))
        self.assertEqual(meta["source_sha256"], hashlib.sha256(raw_csv(rows)).hexdigest())

    def test_station_identity_rejected(self):
        with self.assertRaisesRegex(ValueError, "station identity"):
            self.parse([record("2022-06-01T10:00:00", STATION="01234699999")])

    def test_relocation_or_missing_coordinate_rejected(self):
        for changes in ({"LATITUDE": "51.5006"}, {"LONGITUDE": "-1.2506"},
                        {"ELEVATION": "81.1"}, {"LATITUDE": ""},
                        {"LONGITUDE": "nan"}, {"ELEVATION": "inf"}):
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, "station metadata"):
                self.parse([record("2022-06-01T10:00:00", **changes)])

    def test_no_usable_routine_hours_rejected(self):
        with self.assertRaisesRegex(ValueError, "no routine"):
            self.parse([record("2022-06-01T10:00:00", REPORT_TYPE="FM-16")])


if __name__ == "__main__":
    unittest.main()
