"""Offline regression tests for MCI product denominators and completeness gates."""
import contextlib
import io
import json
import pathlib
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from kiri import mci
from scripts import mci_pilot


class FixedSource:
    """Replace only the external ERA5 reader; accumulation stays real."""
    def fetch(self, timestamp, ids):
        n = len(ids)
        return (np.repeat(np.array([[1000.], [-10.]]), n, axis=1),
                np.full((2, n), .4), np.zeros(n))


class TestCompleteness(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = pathlib.Path(self.temp.name)
        self.cols = mci.Columns([int(mci.col_id(360, 0))], [2], [2])
        self.column_path = self.root / "columns.npz"
        np.savez_compressed(self.column_path, **self.cols.to_dict())

    def accumulate_with_fixture(self, **kwargs):
        reader = types.ModuleType("scripts.mci_era5")
        elapsed = [0.]

        class TimedSource(FixedSource):
            def fetch(self, timestamp, ids):
                result = super().fetch(timestamp, ids)
                elapsed[0] += 1.
                return result

        reader.Source = TimedSource
        # Eight successful slots formerly passed despite a 32-slot plan.
        with patch.dict(sys.modules, {"scripts.mci_era5": reader}), \
                patch.object(mci_pilot.time, "perf_counter", side_effect=lambda: elapsed[0]), \
                contextlib.redirect_stdout(io.StringIO()):
            return mci_pilot.accumulate(self.column_path, 1, (2020, 2020), 8 / 60, self.root / "acc", **kwargs)

    def test_truncated_schedule_is_rejected_by_default(self):
        with self.assertRaisesRegex(RuntimeError, "incomplete"):
            self.accumulate_with_fixture()
        summary = json.loads((self.root / "acc" / "summary_01.json").read_text())
        self.assertFalse(summary["complete"])
        self.assertEqual(summary["planned"], 32)
        self.assertEqual(summary["successful"], 8)

    def test_partial_pilot_requires_explicit_opt_in_and_marks_artifact(self):
        try:
            self.accumulate_with_fixture(allow_partial=True)
        except TypeError as exc:
            self.fail(f"explicit partial-pilot mode is unavailable: {exc}")
        summary = json.loads((self.root / "acc" / "summary_01.json").read_text())
        self.assertFalse(summary["complete"])
        self.assertTrue(summary["partial_allowed"])
        saved = mci.Accumulator.load(self.root / "acc" / "month_01.npz")
        self.assertFalse(saved.meta["complete"])

    def write_legacy_months(self, omit_first=False):
        for month in range(1, 13):
            acc = mci.Accumulator(self.cols)
            plan = mci.slots([2020], [month])
            if omit_first and month == 1:
                plan = plan[1:]
            for t in plan:
                acc.add(t, *FixedSource().fetch(t, self.cols.ids))
            # The old on-disk format had these metadata and no completeness field.
            np.savez_compressed(self.root / f"month_{month:02d}.npz", **self.cols.to_dict(),
                                **{k: getattr(acc, k) for k in acc.FIELDS},
                                meta=np.array(repr({"month": month, "years": [2020, 2020]})))

    def test_complete_old_artifacts_still_render(self):
        self.write_legacy_months()
        clim = mci_pilot.load_climatology(self.root)
        self.assertTrue(np.allclose(clim.h_all, .4))
        self.assertTrue(getattr(clim, "coverage_complete", False))

    def test_old_artifact_with_missing_slot_cannot_bypass_render_gate(self):
        self.write_legacy_months(omit_first=True)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            mci_pilot.load_climatology(self.root)

    def test_partial_render_opt_in_keeps_incomplete_status(self):
        self.write_legacy_months(omit_first=True)
        try:
            clim = mci_pilot.load_climatology(self.root, allow_partial=True)
        except TypeError as exc:
            self.fail(f"partial render mode is unavailable: {exc}")
        self.assertFalse(clim.coverage_complete)


class TestPointLayers(unittest.TestCase):
    def test_monthly_day_night_layers_and_dry_joint_denominator(self):
        cols = mci.Columns([int(mci.col_id(360, 0))], [2], [2])
        accs = {}
        for month in range(1, 13):
            acc = mci.Accumulator(cols)
            for hour, cloud, rain in [(0, .2, 0.), (12, .8, 1.)]:
                acc.add(pd.Timestamp(2020, month, 15, hour), np.array([[1000.], [-10.]]),
                        np.full((2, 1), cloud), np.array([rain]))
            accs[month] = acc
        clim = mci.Climatology.from_months(accs)
        if not hasattr(mci_pilot, "point_layers"):
            self.fail("monthly diel product layers are unavailable")
        layers = mci_pilot.point_layers(clim, np.array([0.]), np.array([0.]), np.array([0.]))
        for month in range(1, 13):
            self.assertAlmostEqual(float(layers[f"cif_day_{month:02d}"][0]), .8, places=6)
            self.assertAlmostEqual(float(layers[f"cif_night_{month:02d}"][0]), .2, places=6)
        self.assertAlmostEqual(float(layers["cif_annual"][0]), .5, places=6)
        self.assertAlmostEqual(float(layers["cif_day"][0]), .8, places=6)
        self.assertAlmostEqual(float(layers["cif_night"][0]), .2, places=6)
        self.assertAlmostEqual(float(layers["cif_dry"][0]), .1, places=6)
        self.assertAlmostEqual(float(layers["below_lowest_level_share"][0]), 0.)


if __name__ == "__main__":
    unittest.main()
