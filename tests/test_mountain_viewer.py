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
    ANNUAL, CLASS, HEIGHT, METRICS, TERRAIN_METRICS, TERRAIN_FLAGS,
    _json_for_html, _triangle_representatives, build_viewer, prepare_payload,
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

    def terrain_fixture(self, source_layers, manifest, updates=None):
        """Small synthetic descriptors exercise joins and rendering, not terrain estimation."""
        self.terrain = self.root / "terrain"
        self.terrain.mkdir(exist_ok=True)
        row, col = np.indices(source_layers[HEIGHT].shape)
        domain = np.isfinite(source_layers[HEIGHT])
        layers = {
            "slope_deg": 10+row.astype(float), "aspect_deg": np.mod(350+col*3., 360),
            "tpi_500m": (row-col)*12., "tpi_2000m": (row-col)*25.,
            "tpi_z_500m": (row-col)*.12, "tpi_z_2000m": (row-col)*.25,
            "neighbourhood_sd_500m": np.full(row.shape, 100.),
            "neighbourhood_sd_2000m": np.full(row.shape, 200.),
            "neighbourhood_coverage_500m": np.ones(row.shape),
            "neighbourhood_coverage_2000m": np.ones(row.shape),
            "terrain_position_class": np.where(row-col > 1, 3., np.where(row-col < -1, 1., 2.)),
        }
        for key in TERRAIN_FLAGS:
            layers[key] = domain.copy()
        for key in set(layers)-TERRAIN_FLAGS:
            layers[key] = np.where(domain, layers[key], np.nan)
        for key, value in (updates or {}).items():
            layers[key] = np.asarray(value)
        report = {
            "schema_version": "kiri.mountain_terrain_report.v1", "status": "computed",
            "source_metadata": manifest["metadata"],
            "source_period": manifest["metadata"]["source_period"],
            "source_files": {name: {"sha256": hashlib.sha256((self.product/name).read_bytes()).hexdigest()}
                             for name in ("manifest.json", "summary.npz")},
            "terrain_definition": {"grid": manifest["grid"], "radii_m": [500, 2000],
                "classification_radius_m": 2000, "classification_z_threshold": 1,
                "interpretation": "Synthetic relative terrain classes, not observed fog.",
                "distance_approximation": "Synthetic test grid."},
        }
        np.savez_compressed(self.terrain / "terrain.npz", **layers)
        (self.terrain / "terrain_report.json").write_text(json.dumps(report))
        return layers, report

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

    def test_terrain_join_keeps_exact_values_static_definitions_and_distinct_scales(self):
        source, manifest = self.fixture(holes=[(0, 0)])
        terrain, _ = self.terrain_fixture(source, manifest)
        data = prepare_payload([self.product], ["試験用"], 3, terrain_dirs=[self.terrain])
        self.assertEqual(len(data["metric_order"]), 37)
        self.assertEqual(set(data["metric_order"]), set(METRICS) | set(TERRAIN_METRICS))
        p = data["products"][0]
        for i, (row, col) in enumerate(zip(p["row"], p["col"])):
            for key in TERRAIN_METRICS:
                self.assertEqual(p["values"][key][i], float(terrain[key][row, col]))
        self.assertEqual(p["metadata_scope"], "sampled_cloud_product_source")
        self.assertEqual(p["terrain_source"]["metadata"]["input_time_support"], "static_terrain")
        for key in TERRAIN_METRICS:
            self.assertEqual(p["definitions"][key]["quantity_kind"], "terrain_diagnostic")
            self.assertEqual(p["definitions"][key]["input_time_support"], "static_terrain")
            self.assertEqual(p["indicator_sources"][key], "terrain_descriptors")
        self.assertEqual(p["definitions"][ANNUAL]["input_time_support"], "sampled_instants")
        self.assertEqual(p["definitions"][HEIGHT]["input_time_support"], "static_terrain")
        styles = data["metric_styles"]
        self.assertEqual(styles["slope_deg"]["limits"], [0, 90])
        self.assertEqual(styles["aspect_deg"]["limits"], [0, 360])
        self.assertEqual(styles["aspect_deg"]["scale"][0][1], styles["aspect_deg"]["scale"][-1][1])
        for key in ("tpi_500m", "tpi_2000m", "tpi_z_500m", "tpi_z_2000m"):
            self.assertEqual(styles[key]["limits"][0], -styles[key]["limits"][1])
            self.assertEqual(styles[key]["kind"], "diverging")
        for key in TERRAIN_FLAGS:
            self.assertEqual(styles[key]["limits"], [0, 1])
            self.assertEqual(styles[key]["kind"], "binary")
        self.assertEqual(styles["terrain_position_class"]["limits"], [1, 3])
        self.assertEqual(styles[CLASS]["limits"], [0, 6])
        groups = {g["id"]: set(g["metrics"]) for g in data["metric_groups"]}
        self.assertEqual(set.union(*groups.values()), set(data["metric_order"]))
        self.assertFalse(groups["cloud"] & groups["terrain"])
        self.assertFalse(groups["terrain"] & groups["support"])
        self.assertIn("terrain_analysis_mask", groups["support"])
        self.assertNotIn("terrain_analysis_mask", groups["terrain"])

    def test_terrain_source_hash_grid_domain_and_export_manifest_mismatches_are_rejected(self):
        source, manifest = self.fixture()
        terrain, report = self.terrain_fixture(source, manifest)
        read = lambda: prepare_payload([self.product], ["試験"], 3, terrain_dirs=[self.terrain])
        path = self.terrain / "terrain_report.json"
        changed = copy.deepcopy(report)
        changed["source_files"]["manifest.json"]["sha256"] = "0"*64
        path.write_text(json.dumps(changed))
        with self.assertRaisesRegex(ValueError, "source-product hash"):
            read()
        changed = copy.deepcopy(report)
        changed["terrain_definition"]["grid"]["transform"][2] += .5
        path.write_text(json.dumps(changed))
        with self.assertRaisesRegex(ValueError, "grid does not match"):
            read()
        path.write_text(json.dumps(report))
        broken = {k: v.copy() for k, v in terrain.items()}
        broken["neighbourhood_coverage_500m"][1, 1] = np.nan
        np.savez_compressed(self.terrain / "terrain.npz", **broken)
        with self.assertRaisesRegex(ValueError, "DSM domain"):
            read()
        np.savez_compressed(self.terrain / "terrain.npz", **terrain)
        (self.terrain / "rasters").mkdir()
        (self.terrain / "rasters/manifest.json").write_text(json.dumps({"grid": manifest["grid"], "metadata": {}}))
        with self.assertRaisesRegex(ValueError, "exported terrain manifest"):
            read()
        with self.assertRaisesRegex(ValueError, "one terrain directory"):
            prepare_payload([self.product], ["試験"], terrain_dirs=[])

    def test_circular_and_category_faces_cannot_create_wraparound_or_intermediate_values(self):
        values = _triangle_representatives([[359, 1, 0], [0, 120, 240], [90, 90, 90]], "circular")
        self.assertAlmostEqual(values[0], 0, places=10)
        self.assertTrue(np.isnan(values[1]))
        self.assertAlmostEqual(values[2], 90, places=10)
        values = _triangle_representatives([[1, 1, 3], [1, 3, 3], [3, 1, 2]], "category")
        np.testing.assert_array_equal(values, [1, 3, 3])
        source, manifest = self.fixture()
        terrain, report = self.terrain_fixture(source, manifest)
        terrain["aspect_deg"][:] = 359
        terrain["aspect_deg"][3, 0] = 1
        terrain["aspect_deg"][0, 3] = 0
        np.savez_compressed(self.terrain / "terrain.npz", **terrain)
        p = prepare_payload([self.product], ["試験"], 3, terrain_dirs=[self.terrain])["products"][0]
        self.assertAlmostEqual(p["face_values"]["aspect_deg"][0], 0, places=10)
        self.assertEqual(len(p["face_values"][CLASS]), 2*len(p["cells"]))

    def test_unsampled_support_flags_and_terrain_nodata_control_faces_without_changing_points(self):
        source, manifest = self.fixture()
        terrain, report = self.terrain_fixture(source, manifest)
        terrain["terrain_analysis_mask"][1, 1] = False
        terrain["tpi_500m"][1, 1] = np.nan
        np.savez_compressed(self.terrain / "terrain.npz", **terrain)
        p = prepare_payload([self.product], ["試験"], 3, terrain_dirs=[self.terrain])["products"][0]
        self.assertTrue(all(v == 1 for v in p["values"]["terrain_analysis_mask"]))
        self.assertEqual(p["face_values"]["terrain_analysis_mask"], [0, 0, 1, 1, 1, 1, 1, 1])
        self.assertEqual(p["invalid_cells"]["tpi_500m"], [0])
        self.assertTrue(all(v is not None for v in p["values"]["tpi_500m"]))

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
