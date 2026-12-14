"""Exercise prespecified terrain sensitivity through the actual calibration CLI."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from scripts.mci_calibrate import main
from tests.test_mci_calibration import panel


class TestMCICalibrateCLI(unittest.TestCase):
    def test_station_dsm_sensitivity_filters_finite_absolute_difference(self):
        data = panel(regions=("alps", "taiwan", "tenerife", "andes", "rockies", "himalaya"), n=12)
        offsets = dict(zip(data.region.unique(), [-250., 250., 251., -300., np.nan, np.inf]))
        data["station_minus_dsm_m"] = data.region.map(offsets)
        data["lowest_level_cf"] = 0.3
        data.loc[0, "y"] = np.nan  # filtering is independent of ascertainment/outcome
        with tempfile.TemporaryDirectory() as d, redirect_stdout(io.StringIO()):
            source, out = Path(d) / "panel.csv", Path(d) / "sensitivity"
            data.to_csv(source, index=False)
            main(["--input", str(source), "--out", str(out),
                  "--max-station-dsm-difference", "250", "--no-final-fit"])
            summary = json.loads((out / "summary.json").read_text())
            audit = summary["sensitivity_filter"]
            self.assertEqual(audit["max_station_dsm_difference_m"], 250.)
            self.assertFalse(audit["selection_uses_outcomes"])
            self.assertEqual(audit["n_original_rows"], 72)
            self.assertEqual(audit["n_retained_rows"], 24)
            self.assertEqual(audit["n_removed_rows"], 48)
            self.assertEqual(audit["n_original_stations"], 6)
            self.assertEqual(audit["n_retained_stations"], 2)
            self.assertEqual(audit["n_removed_stations"], 4)
            self.assertEqual(summary["n_unknown_labels"], 1)
            oof = pd.read_csv(out / "oof_predictions.csv")
            self.assertEqual(set(oof.station_id), {"alps-station", "taiwan-station"})
            self.assertEqual(len(oof), 23)
            self.assertTrue(oof.p_lowest_level_cf.eq(0.3).all())
            self.assertFalse((out / "final_models.joblib").exists())

    def test_requested_sensitivity_requires_measured_difference(self):
        with tempfile.TemporaryDirectory() as d, redirect_stdout(io.StringIO()):
            source, out = Path(d) / "panel.csv", Path(d) / "sensitivity"
            panel(n=12).to_csv(source, index=False)
            with self.assertRaisesRegex(ValueError, "station_minus_dsm_m"):
                main(["--input", str(source), "--out", str(out),
                      "--max-station-dsm-difference", "250", "--no-final-fit"])


if __name__ == "__main__":
    unittest.main()
