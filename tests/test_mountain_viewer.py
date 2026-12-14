import copy
import hashlib
from html.parser import HTMLParser
import importlib.util
import json
from pathlib import Path
import re
import tempfile
import unittest

import numpy as np

from scripts.build_mountain_viewer import (
    ANNUAL, CLASS, HEIGHT, METRICS, _json_for_html, build_viewer, prepare_payload,
)


class _DocumentParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.external_assets = []
        self.ids = set()

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if attrs.get("id"):
            self.ids.add(attrs["id"])
        if (tag in ("script", "img", "iframe") and attrs.get("src")):
            self.external_assets.append(attrs["src"])
        if tag == "link" and attrs.get("href"):
            self.external_assets.append(attrs["href"])


class MountainViewerTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.product = self.root / "product"
        self.product.mkdir()

    def fixture(self, shape=(7, 7), holes=(), updates=None):
        row, col = np.indices(shape)
        layers = {key: (row*10+col).astype(float)/1000 for key in METRICS}
        layers[HEIGHT] = 100+row*10+col.astype(float)
        layers[CLASS] = np.full(shape, 6.)
        layers["night_minus_day_model_cloud_fraction"] = (row-col)/1000.
        for r, c in holes:
            for values in layers.values():
                values[r, c] = np.nan
        for key, value in (updates or {}).items():
            layers[key] = np.asarray(value, dtype=float)
        manifest = {
            "metadata": {
                "quantity_kind": "model_cloud_fraction_diagnostic",
                "terrain_kind": "dsm", "height_reference": "above_dsm", "height_m": 0,
                "source_period": {"start_year": 2011, "end_year": 2020},
                "provenance": {"tile_id": "TEST_TILE", "source_commit": "a"*40},
            },
            "grid": {"shape": list(shape), "crs": "EPSG:4326",
                     "transform": [.001, 0, 138, 0, -.001, 39]},
            "indicators": [{"id": key, "unit": "m" if key == HEIGHT else "1",
                            "display_name_ja": key, "description": "Synthetic test data"}
                           for key in METRICS],
        }
        self.write(layers, manifest)
        return layers, manifest

    def write(self, layers, manifest):
        np.savez_compressed(self.product / "summary.npz", **layers)
        (self.product / "manifest.json").write_text(json.dumps(manifest))

    def payload(self, size=3, label="試験用"):
        return prepare_payload([self.product], [label], size)

    def test_vertices_keep_exact_source_values_coordinates_and_provenance(self):
        layers, _ = self.fixture(shape=(8, 9), holes=[(0, 0)])
        data = self.payload()
        p = data["products"][0]
        self.assertEqual(p["display"]["stride_pixels"], 3)
        for i, (r, c) in enumerate(zip(p["row"], p["col"])):
            self.assertEqual(p["lon"][i], 138+.001*(c+.5))
            self.assertEqual(p["lat"][i], 39-.001*(r+.5))
            self.assertEqual(p["height_m"][i], layers[HEIGHT][r, c])
            for key in METRICS:
                self.assertEqual(p["values"][key][i], layers[key][r, c])
        self.assertEqual(sorted(set(p["row"])), [0, 3, 6])
        first = {r: i for i, r in enumerate(p["row"])}
        self.assertGreater(p["y_km"][first[0]], p["y_km"][first[6]])
        self.assertEqual(p["source_npz_sha256"],
                         hashlib.sha256((self.product / "summary.npz").read_bytes()).hexdigest())
        self.assertEqual(p["source_grid"]["pixel_registration"], "area")
        self.assertLessEqual(max(p["display"]["sample_grid_shape"]), 3)
        self.assertEqual(data["source_period"], {"start_year": 2011, "end_year": 2020})

    def test_mesh_cannot_bridge_an_unsampled_native_nodata_hole(self):
        layers, _ = self.fixture(holes=[(1, 1)])
        p = self.payload()["products"][0]
        self.assertEqual(p["display"]["vertex_count"], 9)  # hole is between display vertices
        self.assertEqual(len(p["cells"]), 3)
        for cell in p["cells"]:
            rows = [p["row"][i] for i in cell[:4]]
            cols = [p["col"][i] for i in cell[:4]]
            native = layers[HEIGHT][min(rows):max(rows)+1, min(cols):max(cols)+1]
            self.assertTrue(np.isfinite(native).all())

    def test_unsampled_metric_gap_and_nonmountain_land_preserve_colour_support(self):
        layers, manifest = self.fixture()
        monthly = "monthly_model_cloud_fraction_01"
        layers[monthly][1, 1] = np.nan
        layers[CLASS][1, 4] = 0
        self.write(layers, manifest)
        p = self.payload()["products"][0]
        self.assertTrue(all(v is not None for v in p["values"][monthly]))  # sampled corners still finite
        self.assertEqual(p["invalid_cells"][monthly], [0])
        self.assertEqual(p["invalid_cells"][ANNUAL], [])
        self.assertEqual([c[4] for c in p["cells"]], [1, 0, 1, 1])

    def test_bad_grid_units_layer_names_period_and_infinities_are_rejected(self):
        layers, manifest = self.fixture()
        cases = []
        m = copy.deepcopy(manifest); m["grid"]["transform"][1] = .0001; cases.append((layers, m))
        m = copy.deepcopy(manifest); m["indicators"][0]["unit"] = "hours"; cases.append((layers, m))
        m = copy.deepcopy(manifest); m["metadata"]["source_period"]["start_year"] = 2025; cases.append((layers, m))
        l = {k: v.copy() for k, v in layers.items()}; l.pop(ANNUAL); cases.append((l, manifest))
        l = {k: v.copy() for k, v in layers.items()}; l[ANNUAL][2, 2] = np.inf; cases.append((l, manifest))
        l = {k: v.copy() for k, v in layers.items()}; l[ANNUAL] = l[ANNUAL][:-1]; cases.append((l, manifest))
        l = {k: v.copy() for k, v in layers.items()}; l[CLASS][2, 2] = 1.5; cases.append((l, manifest))
        for i, (l, m) in enumerate(cases):
            with self.subTest(case=i):
                self.write(l, m)
                with self.assertRaises(ValueError):
                    self.payload()

    def test_json_script_cannot_be_closed_by_source_label_and_nan_is_null(self):
        layers, manifest = self.fixture()
        layers[ANNUAL][0, 0] = np.nan
        self.write(layers, manifest)
        label = '</script><img src="https://example.invalid/track">\u2028&'
        payload = self.payload(label=label)
        encoded = _json_for_html(payload)
        self.assertNotIn("<", encoded)
        self.assertNotIn("\u2028", encoded)
        self.assertNotIn("NaN", encoded)
        restored = json.loads(encoded)
        self.assertEqual(restored["products"][0]["label"], label)
        self.assertIsNone(restored["products"][0]["values"][ANNUAL][0])

    @unittest.skipUnless(importlib.util.find_spec("plotly"), "Plotly is optional")
    def test_standalone_html_publishes_exact_payload_and_preserves_existing_file(self):
        self.fixture()
        output = self.root / "viewer.html"
        label = "試験用 __PLOTLY_JS__ </script>"
        receipt = build_viewer([self.product], [label], output, max_dimension=3)
        json.dumps(receipt, allow_nan=False)
        document = output.read_text()
        parser = _DocumentParser()
        parser.feed(document)
        self.assertFalse(parser.external_assets)
        self.assertTrue({"tile-select", "metric-select", "mountains-only", "vertical-scale",
                         "map-chart", "terrain-chart", "season-chart"} <= parser.ids)
        match = re.search(r'<script id="kiri-data" type="application/json">(.*?)</script>', document, re.S)
        payload = json.loads(match.group(1))
        self.assertEqual(payload["products"][0]["label"], label)
        self.assertEqual(payload["products"][0]["display"]["vertex_count"], 9)
        self.assertEqual(payload["renderer"]["assets"], "Embedded JavaScript; no remote assets or requests required.")
        self.assertEqual(receipt["sha256"], hashlib.sha256(output.read_bytes()).hexdigest())
        before = output.read_bytes()
        with self.assertRaises(FileExistsError):
            build_viewer([self.product], ["試験用"], output)
        self.assertEqual(output.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
