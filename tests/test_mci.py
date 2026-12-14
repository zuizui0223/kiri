import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from kiri import mci


def layer_profile(levels_m, base, top):
    """Cloud fraction 1 inside [base, top], 0 outside, on given full-level heights (top->bottom)."""
    h = np.asarray(levels_m, float)
    return ((h >= base) & (h <= top)).astype(float)


class TestSchedule(unittest.TestCase):
    def test_year_schedule(self):
        s = mci.slots([2020])
        self.assertEqual(len(s), 12 * mci.DAYS_PER_MONTH * len(mci.UTC_HOURS))
        self.assertTrue(s.is_unique)
        self.assertLessEqual(s.day.max(), 28)
        self.assertEqual(set(s.hour), set(mci.UTC_HOURS))

    def test_full_period(self):
        self.assertEqual(len(mci.slots(range(1991, 2021))), 11520)

    def test_month_weights(self):
        self.assertAlmostEqual(mci.month_weights().sum(), 1.0)


class TestGeometry(unittest.TestCase):
    def test_corners(self):
        ids, w = mci.bilinear_corners(np.array([10.1]), np.array([45.1]))
        lon, lat = mci.col_center(ids[:, 0])
        self.assertTrue(np.allclose(sorted(set(lon)), [10.0, 10.25]))
        self.assertTrue(np.allclose(sorted(set(lat)), [45.0, 45.25]))
        self.assertAlmostEqual(w.sum(), 1.0)
        self.assertAlmostEqual(w[0, 0], .6 * .6, places=6)

    def test_negative_longitude(self):
        ids, _ = mci.bilinear_corners(np.array([-16.6]), np.array([28.3]))
        lon, _ = mci.col_center(ids[:, 0])
        self.assertTrue(np.allclose(sorted(set(lon)), [-16.75, -16.5]))

    def test_columns_ragged(self):
        c = mci.Columns.from_minmax([5, 3], [0, 1000], [120, 1010])
        self.assertTrue(np.array_equal(c.ids, [3, 5]))
        z3 = c.z[c.row == 0]
        self.assertLessEqual(z3.min(), 1000); self.assertGreaterEqual(z3.max(), 1010)
        self.assertEqual(c.lookup(np.array([5, 4]))[1], -1)


class TestProfile(unittest.TestCase):
    def test_interp_flags(self):
        h = np.array([[300.], [200.], [100.]])
        c = np.array([[0.], [1.], [.5]])
        v, b, a = mci.profile_at(np.repeat(h, 4, 1), np.repeat(c, 4, 1), np.array([150., 250., 50., 400.]))
        self.assertAlmostEqual(v[0], .75); self.assertAlmostEqual(v[1], .5)
        self.assertTrue(b[2]); self.assertAlmostEqual(v[2], .5)
        self.assertTrue(a[3]); self.assertTrue(np.isnan(v[3]))


class TestAccumulation(unittest.TestCase):
    def setUp(self):
        # two neighbouring columns at lat 28.25, lon -16.75 / -16.5
        self.ids = mci.col_id(np.array([int((28.25 + 90) * 4)] * 2), np.array([int((360 - 16.75) * 4), int((360 - 16.5) * 4)]))
        self.cols = mci.Columns.from_minmax(self.ids, [0, 0], [2500, 2500])
        self.levels = np.linspace(6000, 10, len(mci.LEVELS))

    def run_month(self, month, wet=False):
        acc = mci.Accumulator(self.cols)
        H = np.repeat(self.levels[:, None], 2, 1)
        C = np.stack([layer_profile(self.levels, 800, 1600), layer_profile(self.levels, 1200, 2000)], 1)
        for t in mci.slots([2020], [month]):
            acc.add(t, H, C, np.array([1.0 if wet else 0.0, 0.0]))
        return acc

    def test_belt(self):
        clim = mci.Climatology.from_months({m: self.run_month(m) for m in range(1, 13)})
        lon0, lat0 = mci.col_center(self.cols.ids)
        z = np.array([500., 1000., 1400., 1800., 2300.])
        f = clim.query(np.full(5, lon0[0]), np.full(5, lat0[0]), z)
        a = mci.annual(f)
        self.assertTrue(a[0] < .05 and a[2] > .95 and a[4] < .05)
        # Midway between the columns: belt at 1400 shared, 1800 only in the second column
        f = clim.query(np.full(5, (lon0[0] + lon0[1]) / 2), np.full(5, lat0[0]), z)
        a = mci.annual(f)
        fd = clim.query(np.full(5, lon0[0]), np.full(5, lat0[0]), z, table="diel")
        self.assertEqual(fd.shape, (12, 2, 5))
        self.assertGreater(a[2], .95)
        self.assertTrue(.4 < a[3] < .6)

    def test_day_night_and_dry(self):
        acc = self.run_month(6, wet=True)
        self.assertEqual(acc.n_all.sum(axis=0)[0], 32)
        self.assertGreater(acc.n_all[0, 0], 0); self.assertGreater(acc.n_all[1, 0], 0)
        self.assertEqual(acc.n_dry[:, 0].sum(), 0)          # column 0 always wet
        self.assertEqual(acc.n_dry[:, 1].sum(), 32)
        clim = mci.Climatology.from_months({m: (acc if m == 6 else self.run_month(m)) for m in range(1, 13)})
        lon0, lat0 = mci.col_center(self.cols.ids)
        fd = clim.query(np.array([lon0[0]]), np.array([lat0[0]]), np.array([1200.]), table="dry")
        self.assertAlmostEqual(float(fd[5, 0]), 0.0)
        self.assertGreater(float(fd[4, 0]), .95)

    def test_save_load_merge(self):
        a = self.run_month(1)
        with tempfile.TemporaryDirectory() as d:
            a.save(d + "/a.npz", month=1)
            b = mci.Accumulator.load(d + "/a.npz")
        b.merge(a)
        self.assertTrue(np.allclose(b.s_all, 2 * a.s_all))
        self.assertTrue(np.array_equal(b.n_all, 2 * a.n_all))

    def test_invalid_profile_not_counted(self):
        acc = mci.Accumulator(self.cols)
        H = np.repeat(self.levels[:, None], 2, 1); H[3, 1] = np.nan
        C = np.zeros_like(H)
        acc.add(pd.Timestamp("2020-01-01T00:00"), H, C, np.zeros(2))
        self.assertEqual(acc.n_missing.tolist(), [0, 1])
        self.assertEqual(acc.n_all[:, 1].sum(), 0)

    def test_polar_day_keeps_pooled_frequency(self):
        cols = mci.Columns([int(mci.col_id(640, 0))], [2], [2])  # 70 N, z=0 m
        acc = mci.Accumulator(cols)
        for hour in range(0, 24, 3):
            acc.add(pd.Timestamp(2020, 6, 21, hour), np.array([[1000.], [-10.]]),
                    np.array([[.4], [.4]]), np.array([0.]))
        clim = mci.Climatology.from_months({6: acc})
        self.assertEqual(acc.n_all[:, 0].tolist(), [8, 0])
        self.assertAlmostEqual(float(clim.h_all[5, 0]), .4, places=6)
        self.assertTrue(np.isnan(clim.f_all[5, 1, 0]))

    def test_polar_night_keeps_pooled_frequency(self):
        cols = mci.Columns([int(mci.col_id(640, 0))], [2], [2])
        acc = mci.Accumulator(cols)
        for hour in range(0, 24, 3):
            acc.add(pd.Timestamp(2020, 12, 21, hour), np.array([[1000.], [-10.]]),
                    np.array([[.4], [.4]]), np.array([0.]))
        clim = mci.Climatology.from_months({12: acc})
        self.assertEqual(acc.n_all[:, 0].tolist(), [0, 8])
        self.assertAlmostEqual(float(clim.h_all[11, 0]), .4, places=6)

    def test_profile_gathers_respect_requested_chunk_bound(self):
        try:
            acc = mci.Accumulator(self.cols, chunk_entries=7)
        except TypeError as exc:
            self.fail(f"bounded gather is unavailable: {exc}")
        original = mci.profile_at

        def bounded_profile(h, c, z, **kwargs):
            # Guard the expensive gathered input, while exercising real interpolation.
            self.assertLessEqual(h.shape[1], 7)
            return original(h, c, z, **kwargs)

        H = np.repeat(self.levels[:, None], 2, 1)
        with patch.object(mci, "profile_at", side_effect=bounded_profile):
            acc.add(pd.Timestamp("2020-06-21T12:00"), H, np.full_like(H, .4), np.zeros(2))
        self.assertTrue(np.allclose(acc.s_all.sum(0), .4))


class TestAnnualDiel(unittest.TestCase):
    def calculate(self, values, shares):
        if not hasattr(mci, "annual_diel"):
            self.fail("annual daytime/nighttime weighting is not implemented")
        return mci.annual_diel(values, shares)

    def test_monthly_diel_fraction_is_weighted_by_diel_hours(self):
        # January and July both have 31 days. Only these months have daytime
        # in this deliberately simplified fixture: 16 h/day vs 8 h/day.
        f = np.full((12, 2, 1), np.nan)
        share = np.zeros_like(f)
        f[0, 0, 0], f[6, 0, 0] = 1., 0.
        share[0, 0, 0], share[6, 0, 0] = 2 / 3, 1 / 3
        f[:, 1, 0] = .2
        share[:, 1, 0] = 1 - share[:, 0, 0]
        result = self.calculate(f, share)
        self.assertAlmostEqual(float(result[0, 0]), 2 / 3)
        self.assertAlmostEqual(float(result[1, 0]), .2)

    def test_missing_supported_month_does_not_become_zero(self):
        f = np.full((12, 2, 1), .4)
        share = np.full_like(f, .5)
        f[0, 0, 0] = np.nan
        result = self.calculate(f, share)
        self.assertTrue(np.isnan(result[0, 0]))
        self.assertAlmostEqual(float(result[1, 0]), .4)

    def test_entire_year_without_a_stratum_stays_undefined(self):
        f = np.full((12, 2, 1), np.nan)
        share = np.zeros_like(f)
        f[:, 1, 0] = .3
        share[:, 1, 0] = 1
        result = self.calculate(f, share)
        self.assertTrue(np.isnan(result[0, 0]))
        self.assertAlmostEqual(float(result[1, 0]), .3)


class TestPilotOrder(unittest.TestCase):
    def test_prefix_balanced(self):
        from scripts.mci_pilot import ordered_slots
        s = ordered_slots(range(2011, 2021), 6)
        self.assertEqual(len(s), 320)
        first = s[:80]                       # first sample day of every year, all hours
        self.assertEqual(len(set(first.year)), 10)
        self.assertEqual(sorted(set(first.hour)), list(mci.UTC_HOURS))


class TestKapos(unittest.TestCase):
    def test_classes(self):
        e = np.array([200, 600, 600, 1200, 1200, 2000, 2000, 3000, 4000, 5000, np.nan])
        s = np.array([10, 0, 0, 6, 1, 3, 1, 0, 0, 0, 0])
        r = np.array([900, 400, 100, 0, 100, 0, 0, 0, 0, 0, 0])
        self.assertEqual(mci.kapos_classes(e, s, r).tolist(), [0, 6, 0, 5, 0, 4, 0, 3, 2, 1, 0])


if __name__ == "__main__":
    unittest.main()
