"""Terrain halos must preserve gradients across tile edges and missing-data support."""
import unittest
import tempfile
from pathlib import Path
import numpy as np


class TestTerrainHalo(unittest.TestCase):
    def plane(self, w, s, n=100):
        row, col = np.indices((n, n))
        # Fixed metric coordinates appropriate to the test latitude, across tiles.
        dx = 111320. * np.cos(np.deg2rad(.5))
        return 500. + .1 * (w + (col + .5) / n) * dx + .2 * (s + 1 - (row + .5) / n) * 111320.

    def test_east_boundary_has_same_planar_gradient_as_interior(self):
        from kiri.mci_terrain import terrain_with_halo
        got = terrain_with_halo(lambda w, s: self.plane(w, s), .999, .5, sigma_m=500.)
        self.assertTrue(got["terrain_supported"])
        self.assertAlmostEqual(got["dzdx_east"], .1, places=6)
        self.assertAlmostEqual(got["dzdy_north"], .2, places=6)
        self.assertIn([1, 0], got["terrain_tiles"])

    def test_corner_reads_real_north_and_west_neighbors(self):
        from kiri.mci_terrain import terrain_with_halo
        got = terrain_with_halo(lambda w, s: self.plane(w, s), .001, .999, sigma_m=500.)
        self.assertTrue(got["terrain_supported"])
        self.assertEqual(len(got["terrain_tiles"]), 4)
        self.assertIn([-1, 1], got["terrain_tiles"])
        self.assertGreater(got["dzdy_north"], 0.)

    def test_missing_neighbor_is_not_padded_with_center_edge_or_zero(self):
        from kiri.mci_terrain import terrain_with_halo
        got = terrain_with_halo(lambda w, s: self.plane(w, s) if w == 0 else None,
                                .999, .5, sigma_m=500.)
        self.assertFalse(got["terrain_supported"])
        self.assertTrue(np.isfinite(got["dsm_m"]))
        self.assertTrue(np.isnan(got["dzdx_east"]))
        self.assertIn([1, 0], got["terrain_missing_tiles"])

    def test_interior_matches_previous_single_tile_method(self):
        from kiri.mci_terrain import terrain_with_halo
        from scripts.mci_station_features import terrain_point
        z = self.plane(0, 0)
        new = terrain_with_halo(lambda w, s: z, .5, .5, sigma_m=500.)
        old = terrain_point(z, .5, .5, 0, 0, sigma_m=500.)
        for key in ["dsm_m", "terrain_slope", "dzdx_east", "dzdy_north"]:
            self.assertAlmostEqual(new[key], old[key], places=9)


class TestPointRegisteredSourceHalo(unittest.TestCase):
    def write_source(self, root, w, s):
        import rasterio
        from rasterio.transform import from_origin
        n = 100
        row, col = np.indices((n, n))
        dx = 111320. * np.cos(np.deg2rad(.5))
        z = 2000. + .1 * (w + col / n - 1) * dx + .2 * (s + .5 - row / n) * 111320.
        path = Path(root) / f"{w}_{s}.tif"
        # Copernicus point registration: the first sample is on the tile boundary.
        with rasterio.open(path, "w", driver="GTiff", width=n, height=n, count=1,
                           crs="EPSG:4326", dtype="float64", nodata=np.nan,
                           transform=from_origin(w - .5/n, s + 1 + .5/n, 1/n, 1/n)) as dst:
            dst.write(z, 1)
        return path

    def test_mosaic_before_warp_does_not_create_a_nodata_seam(self):
        from kiri.mci_terrain import terrain_from_sources
        with tempfile.TemporaryDirectory() as tmp:
            paths = {(w, 0): self.write_source(tmp, w, 0) for w in [0, 1]}
            result = terrain_from_sources(lambda w, s: paths.get((w, s)), .999, .5,
                                          sigma_m=500., pixels_per_degree=100)
        self.assertTrue(result["terrain_supported"])
        self.assertAlmostEqual(result["dzdx_east"], .1, places=5)
        self.assertAlmostEqual(result["dzdy_north"], .2, places=5)

    def test_missing_raw_neighbor_stays_unsupported(self):
        from kiri.mci_terrain import terrain_from_sources
        with tempfile.TemporaryDirectory() as tmp:
            path = self.write_source(tmp, 0, 0)
            result = terrain_from_sources(lambda w, s: path if (w, s) == (0, 0) else None,
                                          .999, .5, sigma_m=500., pixels_per_degree=100)
        self.assertFalse(result["terrain_supported"])
        self.assertIn([1, 0], result["terrain_missing_tiles"])

    def test_source_nodata_cannot_be_filled_by_bilinear_renormalization(self):
        import rasterio
        from kiri.mci_terrain import terrain_from_sources
        with tempfile.TemporaryDirectory() as tmp:
            paths = {(w, 0): self.write_source(tmp, w, 0) for w in [0, 1]}
            with rasterio.open(paths[(1, 0)], "r+") as src:
                z = src.read(1)
                z[50, 0] = np.nan
                src.write(z, 1)
            result = terrain_from_sources(lambda w, s: paths.get((w, s)), .999, .5,
                                          sigma_m=500., pixels_per_degree=100)
        self.assertFalse(result["terrain_supported"])
        self.assertEqual(result["terrain_reason"], "source_nodata")

    def test_finite_invalid_source_height_cannot_be_averaged_into_valid_range(self):
        import rasterio
        from kiri.mci_terrain import terrain_from_sources
        with tempfile.TemporaryDirectory() as tmp:
            paths = {(w, 0): self.write_source(tmp, w, 0) for w in [0, 1]}
            with rasterio.open(paths[(1, 0)], "r+") as src:
                z = src.read(1)
                z[50, 0] = 10000.
                src.write(z, 1)
            result = terrain_from_sources(lambda w, s: paths.get((w, s)), .999, .5,
                                          sigma_m=500., pixels_per_degree=100)
        self.assertFalse(result["terrain_supported"])
        self.assertEqual(result["terrain_reason"], "source_nodata")


if __name__ == "__main__":
    unittest.main()
