"""Scientific ingestion boundaries for the held-out Zeppelin source.

The tests protect time support, unknown/absent measurements, and failure provenance.
They do not tune or evaluate a cloud model and do not contact any data provider.
"""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import xarray as xr

from scripts.mci_zeppelin import (
    Anonymous, URL, acquire, download_archive, normalize, normalized_frame, summarize_frame,
)


def fixture():
    data = xr.Dataset(
        {
            "time_bounds": (("time", "boundaries"), [[0, 300], [600, 900], [1200, 1500]]),
            "cloud_flag": ("time", np.array(["yes", "no", None], dtype=object)),
            "visibility_mean": ("time", [500.0, 2000.0, np.nan]),
            "visibility_max": ("time", [1200.0, 3000.0, np.nan]),
            "temperature": ("time", [2.0, -3.0, np.nan]),
            "wind_direction": ("time", [30.0, 300.0, np.nan]),
            "wind_speed": ("time", [3.0, 2.0, np.nan]),
            "updraft_velocity": ("time", [1.0, 0.0, np.nan]),
            "cloud_particle_size_distribution": (
                ("time", "cloud_diameters"), [[10.0, 0.0], [np.nan, np.nan], [0.0, 0.0]]
            ),
        },
        coords={"time": [0, 600, 1200], "boundaries": ["left", "right"],
                "cloud_diameters": [5e-6, 10e-6]},
    )
    # Midpoints and bounds deliberately have different origins, like the actual source.
    data.time.attrs.update(time_zone="UTC", units="seconds since 2017-01-01 00:02:30",
                           calendar="proleptic_gregorian")
    data.time_bounds.attrs.update(time_zone="UTC", units="seconds since 2017-01-01 00:00:00",
                                  calendar="proleptic_gregorian")
    for name, units in {
        "visibility_mean": "m", "visibility_max": "m", "temperature": "C",
        "wind_direction": "deg", "wind_speed": "m s-1", "updraft_velocity": "m s-1",
        "cloud_particle_size_distribution": "cm-3", "cloud_diameters": "m",
    }.items():
        data[name].attrs["units"] = units
    return data


class Response:
    def __init__(self, status, body=b""):
        self.status_code = status
        self.url = URL
        self.body = body
        self.closed = False

    def iter_content(self, chunk_size):
        yield self.body

    def close(self):
        self.closed = True


class TestZeppelinSemantics(unittest.TestCase):
    def test_distinct_utc_origins_and_named_time_boundaries(self):
        table = normalized_frame(fixture().sel(boundaries=["right", "left"]))
        self.assertEqual(table.time_utc.iloc[0], pd.Timestamp("2017-01-01T00:02:30Z"))
        self.assertEqual(table.interval_start_utc.iloc[0], pd.Timestamp("2017-01-01T00:00:00Z"))
        self.assertEqual(table.interval_end_utc.iloc[0], pd.Timestamp("2017-01-01T00:05:00Z"))
        self.assertEqual(table.interval_duration_s.tolist(), [300.0, 300.0, 300.0])

    def test_missing_particles_and_unknown_flag_do_not_become_clear_air(self):
        table = normalized_frame(fixture())
        self.assertEqual(len(table), 3)
        self.assertEqual(table.source_row_id.tolist(), [0, 1, 2])
        self.assertEqual(table.fm120_finite_bins.tolist(), [2, 0, 2])
        self.assertEqual(table.fm120_positive_bins.tolist(), [1, 0, 0])
        self.assertTrue(pd.isna(table.source_cloud_flag.iloc[2]))
        self.assertTrue(pd.isna(table.visibility_mean_m.iloc[2]))
        self.assertTrue(pd.isna(table.temperature_c.iloc[2]))
        summary = summarize_frame(table)
        self.assertEqual(summary["cloud_yes_rows"], 1)
        self.assertEqual(summary["cloud_no_rows"], 1)
        self.assertEqual(summary["cloud_unknown_rows"], 1)
        self.assertEqual(summary["fm120_no_finite_rows"], 1)
        self.assertEqual(summary["fm120_valid_all_zero_rows"], 1)
        self.assertFalse(summary["missing_is_clear"])

    def test_source_flags_are_not_replaced_by_particle_or_visibility_labels(self):
        source = fixture()
        before = normalized_frame(source)
        source.cloud_particle_size_distribution.values[:] = 0.0
        after = normalized_frame(source)
        pd.testing.assert_series_equal(before.source_cloud_flag, after.source_cloud_flag)
        self.assertEqual(after.source_cloud_flag.iloc[0], "yes")
        self.assertEqual(summarize_frame(after)["strict_visible_below_1km_5min_rows"], 0)
        self.assertEqual(summarize_frame(after)["source_yes_but_visibility_max_not_below_1km_rows"], 1)
        self.assertTrue({"y", "label", "cloud_truth"}.isdisjoint(after.columns))
        self.assertFalse(summarize_frame(after)["external_model_validation_executed"])

    def test_unresolved_units_or_timezone_fail_instead_of_guessing(self):
        for variable, attribute, bad_value in [
            ("time_bounds", "time_zone", "local"),
            ("visibility_mean", "units", "km"),
        ]:
            with self.subTest(variable=variable):
                data = fixture()
                data[variable].attrs[attribute] = bad_value
                with self.assertRaises(ValueError):
                    normalized_frame(data)

    def test_overlapping_intervals_are_not_double_counted(self):
        data = fixture()
        data.time_bounds.values[1] = [100, 400]
        with self.assertRaisesRegex(ValueError, "Overlapping"):
            normalized_frame(data)


class TestZeppelinAcquisition(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.out = Path(temporary.name)

    def test_access_denial_is_one_request_no_observations_and_audited(self):
        response = Response(403, b"Your request was blocked.")
        calls = []

        def get(url, **kwargs):
            self.assertFalse(kwargs["allow_redirects"])
            self.assertIsInstance(kwargs["auth"], Anonymous)
            calls.append(url)
            return response

        with self.assertRaisesRegex(ValueError, "HTTP 403"):
            acquire(self.out, get=get)
        self.assertEqual(calls, [URL])
        self.assertTrue(response.closed)
        record = json.loads((self.out / "zeppelin_reproduction_retrieval.json").read_text())
        self.assertEqual(record["status"], "source_unavailable")
        self.assertFalse(record["complete"])
        self.assertFalse((self.out / "zeppelin_scan_observations.csv.gz").exists())
        self.assertFalse((self.out / "zeppelin_bolin_data.zip").exists())

    def test_changed_archive_is_not_accepted_or_extracted(self):
        response = Response(200, b"different archive version")
        with self.assertRaisesRegex(ValueError, "Archive changed"):
            download_archive(self.out / "zeppelin_bolin_data.zip", get=lambda *a, **k: response)
        record = json.loads((self.out / "zeppelin_reproduction_retrieval.json").read_text())
        self.assertEqual(record["status"], "hash_mismatch")
        self.assertFalse((self.out / "zeppelin_bolin_data.zip").exists())
        self.assertFalse((self.out / "zeppelin_bolin_data.part").exists())

    def test_unreviewed_input_cannot_generate_an_observation_table(self):
        source = self.out / "different.nc4"
        source.write_bytes(b"not the audited data")
        with self.assertRaisesRegex(ValueError, "audited Bolin"):
            normalize(source, self.out)
        self.assertFalse((self.out / "zeppelin_scan_observations.csv.gz").exists())

    def test_anonymous_auth_does_not_send_a_saved_authorization_header(self):
        request = requests.Request("GET", URL, headers={"Authorization": "private"}).prepare()
        self.assertNotIn("Authorization", Anonymous()(request).headers)


if __name__ == "__main__":
    unittest.main()
