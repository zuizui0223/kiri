"""Source/QC/time/height semantics for the fixed DWD Brocken observation audit."""
from copy import deepcopy
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

from scripts.mci_dwd_visibility import (
    DOCS, LABEL_COLUMNS, acquire, build_hourly, code_value, coverage, endpoint_labels,
    load_frozen, numeric, position_and_height, read_product, source_time, write_csv,
)


UTC = timezone.utc


class TestDwdVisibility(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.protocol, cls.manifest, cls.metadata, cls.codebook = load_frozen()

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def labels(self, vis, code, qv=3, qw=3, accepted=(3,)):
        return endpoint_labels(vis, qv, code, qw, self.codebook, accepted_qn=accepted)

    def test_low_visibility_is_distinct_from_confirmed_fog(self):
        low, _, fog, reason = self.labels(500, 61)
        self.assertEqual(low, 1)  # Rain can reduce visibility without a current fog code.
        self.assertIsNone(fog)
        self.assertEqual(reason, "low_visibility_without_current_local_fog_code")
        self.assertEqual(self.labels(1500, 61)[2], 0)
        self.assertEqual(self.labels(500, 45)[2], 1)
        self.assertEqual(self.labels(500, 130)[2], 1)
        self.assertEqual(self.labels(500, 133)[2], 1)
        self.assertIsNone(self.labels(1500, 45)[2])
        self.assertEqual(self.labels(1000, 0)[0], 0)

    def test_dwd_native_weather_codes_not_blind_noaa_automatic_mapping(self):
        self.assertIsNone(self.labels(500, 30)[2])  # DWD30 means dust/sandstorm, not auto fog.
        self.assertIsNone(self.labels(500, 5)[2])
        self.assertIsNone(self.labels(1500, -1)[2])  # Explicitly unreported, not clear.
        self.assertIsNone(self.labels(1500, 106)[2])  # Reserved native code, not a negative.
        for code in (11, 12, 28, 40, 41, 120, 131):
            with self.subTest(code=code):
                self.assertIsNone(self.labels(500, code)[2])
                self.assertIsNone(self.labels(1500, code)[2])
        self.assertEqual(self.labels(1500, 100)[2], 0)

    def test_qn3_addendum_does_not_override_strict_qn10(self):
        self.assertEqual(self.labels(500, 45)[0], 1)
        self.assertEqual(self.labels(500, 45)[2], 1)
        strict = self.labels(500, 45, accepted=(10,))
        self.assertIsNone(strict[0])
        self.assertIsNone(strict[2])
        self.assertEqual(self.labels(500, 45, qv=10, qw=10, accepted=(10,))[2], 1)
        self.assertIsNone(self.labels(1500, 0, qw=None)[2])

    def test_missing_invalid_and_zero_visibility_are_distinct(self):
        self.assertEqual(numeric("-999"), (None, "missing"))
        self.assertEqual(numeric(""), (None, "missing"))
        self.assertEqual(numeric("nan"), (None, "invalid_numeric"))
        self.assertEqual(numeric("0"), (0.0, "numeric"))
        self.assertIsNone(code_value("1.5"))
        self.assertEqual(code_value("-1"), -1)
        self.assertIsNone(self.labels(None, 0)[0])
        self.assertIsNone(self.labels(-2, 0)[2])
        self.assertEqual(self.labels(0, 45)[2], 1)

    def test_only_dated_instrument_records_receive_fs11_height(self):
        stamp = source_time("2020020100")
        good = position_and_height(stamp, "I", self.metadata)
        self.assertTrue(good["height_query_supported"])
        self.assertAlmostEqual(good["measurement_elevation_m"], 1157.68)
        self.assertEqual(good["sensor_height_agl_m"], 23)
        self.assertEqual(good["latitude"], 51.7986)
        self.assertEqual(good["longitude"], 10.6183)
        for date, method in (("2017010100", "P"), ("2017010100", "I"),
                             ("2020020100", "P"), ("2020010300", "I"),
                             ("2020122000", "I"), ("2020020100", "-999")):
            with self.subTest(date=date, method=method):
                row = position_and_height(source_time(date), method, self.metadata)
                self.assertFalse(row["height_query_supported"])
                self.assertIsNone(row["measurement_elevation_m"])
                self.assertIsNone(row["elevation_m"])
                self.assertEqual(row["station_elevation_m"], 1134.68)

    def test_overlapping_sensor_metadata_does_not_choose_an_arbitrary_height(self):
        metadata = deepcopy(self.metadata)
        epoch = next(r for r in metadata["published_visibility_device_epochs"] if r["Von_Datum"] == "20200106")
        metadata["published_visibility_device_epochs"].append(deepcopy(epoch))
        row = position_and_height(source_time("2020020100"), "I", metadata)
        self.assertFalse(row["height_query_supported"])
        self.assertEqual(row["dated_device_epoch_count"], 2)

    def test_full_leap_calendar_retains_absent_and_missing_hours(self):
        protocol = deepcopy(self.protocol)
        protocol["normalized_years"] = [2020]
        a, b = source_time("2020010100"), source_time("2020022900")
        products = {
            "visibility": {a: {"V_VV": "-999", "V_VV_I": "I", "QN_8": "3"},
                           b: {"V_VV": "2000", "V_VV_I": "I", "QN_8": "3"}},
            "weather_phenomena": {b: {"WW": "-1", "WW_TEXT": "Wetter wurde nicht gemeldet", "QN_8": "3"}},
            "cloud_type": {},
        }
        rows = build_hourly(products, protocol, self.metadata, self.codebook)
        self.assertEqual(len(rows), 8784)
        self.assertTrue(rows[0]["visibility_source_present"])
        self.assertIsNone(rows[0]["y_low_visibility_qn3"])
        self.assertFalse(rows[1]["visibility_source_present"])
        self.assertIsNone(rows[1]["y_low_visibility_qn3"])
        leap = next(r for r in rows if r["time"] == b.isoformat())
        self.assertEqual(leap["y_low_visibility_qn3"], 0)
        self.assertIsNone(leap["y_confirmed_fog_qn3"])
        self.assertIsNone(leap["y_low_visibility_qn10"])
        self.assertIsNone(leap["cloud_layer_1_lower_boundary_m_raw"])
        self.assertNotIn("y", leap)
        year = coverage(rows, ["year"])[0]
        self.assertEqual(year["visibility_source_hours"], 2)
        self.assertEqual(year["visibility_valid_hours"], 1)
        self.assertEqual(year["visibility_absent_hours"], 8782)
        self.assertEqual(year["y_low_visibility_qn3_known"], 1)

    def test_source_time_uses_documented_utc_and_rejects_hour_24(self):
        self.assertEqual(source_time("2020022903"), datetime(2020, 2, 29, 3, tzinfo=UTC))
        for token in ("2020022924", "2020130100", "2020-02-29T03:00:00"):
            with self.subTest(token=token), self.assertRaises(ValueError):
                source_time(token)

    def make_zip(self, product_text):
        meta = ("Stations_ID;Von_Datum;Bis_Datum;Parameter;Zusatz-Info\n"
                "722;20010401;20260418;V_VV;in UTC\n")
        contents = {"Metadaten_Parameter_vv_stunde_00722.txt": meta.encode("cp1252"),
                    "produkt_vv_stunde_00722.txt": product_text.encode("cp1252")}
        path = self.root / "fixture.zip"
        with zipfile.ZipFile(path, "w") as z:
            for name, payload in contents.items():
                z.writestr(name, payload)
        spec = dict(product_member="produkt_vv_stunde_00722.txt", members={name: dict(sha256=hashlib.sha256(body).hexdigest()) for name, body in contents.items()})
        return path, spec

    def test_duplicate_or_wrong_station_source_rows_fail_closed(self):
        header = "STATIONS_ID;MESS_DATUM;QN_8;V_VV_I;V_VV;eor\n"
        path, spec = self.make_zip(header + "722;2020010100;3;P;1000;eor\n722;2020010100;3;P;500;eor\n")
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            read_product(path, spec, "visibility", [2020])
        path, spec = self.make_zip(header + "723;2020010100;3;P;1000;eor\n")
        with self.assertRaisesRegex(ValueError, "Unexpected station"):
            read_product(path, spec, "visibility", [2020])

    def test_wrong_archive_bytes_are_not_silently_redownloaded(self):
        path = self.root / "visibility.zip"
        path.write_bytes(b"different source")
        manifest = {"archives": {"visibility": dict(local_filename=path.name, bytes=1, sha256="0" * 64,
            url="https://opendata.dwd.de/climate_environment/CDC/observations_germany/climate/hourly/visibility/historical/fixed.zip")}}
        calls = []
        with self.assertRaisesRegex(ValueError, "Cached"):
            acquire(manifest, self.root, download=True, get=lambda *a, **k: calls.append(a))
        self.assertEqual(calls, [])

    def test_normalized_csv_gzip_is_byte_reproducible_and_preserves_unknown(self):
        rows = [dict(station_id="DWD_00722", time="2020-01-01T00:00:00+00:00", y_low_visibility_qn10=None)]
        a, b = self.root / "a.csv.gz", self.root / "b.csv.gz"
        write_csv(a, rows, compressed=True)
        write_csv(b, rows, compressed=True)
        self.assertEqual(a.read_bytes(), b.read_bytes())
        self.assertTrue(gzip.decompress(a.read_bytes()).endswith(b"+00:00,\n"))


if __name__ == "__main__":
    unittest.main()
