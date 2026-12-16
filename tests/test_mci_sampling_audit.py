"""Archive consistency regressions for MCI sampling, including corrupted counts."""
from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from kiri.mci_sampling_audit import audit_mci_sampling, _diel_counts, _schedule


class SamplingAuditTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        for month in range(1, 13):
            d = self.root / f"month_{month:02d}"
            d.mkdir()
            times = _schedule(2011, 2011, month)
            ids = np.array([518400], np.int64)  # 0 degrees latitude, 0 degrees longitude
            n = _diel_counts(times, ids)
            arrays = dict(ids=ids, lo=np.array([2]), hi=np.array([2]),
                          n_all=n, n_dry=n.copy(), n_missing=np.array([0]),
                          n_above=np.zeros((2, 1), np.int32), n_below=np.zeros((2, 1), np.int32),
                          s_all=.25 * n, s_dry=.25 * n,
                          meta=np.array(repr(dict(month=month, years=[2011, 2011]))))
            np.savez_compressed(d / f"month_{month:02d}.npz", **arrays)
            summary = dict(status="pilot_accumulation", month=month, years=[2011, 2011],
                           planned=32, attempted=32, successful=32, years_covered=[2011],
                           hours_day=int(n[0].max()), hours_night=int(n[1].max()))
            ledger = [dict(slot=t.replace(tzinfo=None).isoformat(), status="ok", invalid_columns=0) for t in times]
            (d / f"summary_{month:02d}.json").write_text(json.dumps(summary))
            (d / f"ledger_{month:02d}.json").write_text(json.dumps(ledger))

    def tearDown(self):
        self.temp.cleanup()

    def audit(self):
        return audit_mci_sampling(self.root, 2011, 2011)

    def alter_json(self, name, mutate):
        path = self.root / "month_01" / f"{name}_01.json"
        value = json.loads(path.read_text())
        mutate(value)
        path.write_text(json.dumps(value))

    def alter_npz(self, mutate):
        path = self.root / "month_01" / "month_01.npz"
        with np.load(path, allow_pickle=False) as f:
            arrays = {k: f[k] for k in f.files}
        mutate(arrays)
        np.savez_compressed(path, **arrays)

    def test_complete_schedule_and_hashed_sources(self):
        result = self.audit()
        self.assertEqual(result["status"], "passed")
        self.assertEqual(result["total"]["planned"], 384)
        self.assertEqual(result["total"]["column_valid_sample_count_range"], [384, 384])
        self.assertEqual(len(result["source_files"]), 36)
        self.assertTrue(all(len(a["sha256"]) == 64 for a in result["source_files"]))
        self.assertEqual(result["time_support"], "scheduled_snapshot_samples")
        self.assertFalse(result["raw_profiles_retained"])
        plan = _schedule(2011, 2020, 1)
        self.assertEqual(len(plan), 320)
        self.assertEqual(plan[0], datetime(2011, 1, 6, 0, tzinfo=timezone.utc))
        self.assertEqual(plan[-1], datetime(2020, 1, 22, 21, tzinfo=timezone.utc))

    def test_duplicate_or_missing_samples_rejected(self):
        self.alter_json("ledger", lambda x: x.__setitem__(1, x[0].copy()))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.audit()

    def test_failed_slot_rejected(self):
        self.alter_json("ledger", lambda x: x[0].update(status="failed"))
        with self.assertRaisesRegex(ValueError, "failed"):
            self.audit()

    def test_wrong_timestamp_and_source_period_rejected(self):
        self.alter_json("ledger", lambda x: x[0].update(slot="2011-01-07T00:00:00"))
        with self.assertRaisesRegex(ValueError, "sampling schedule"):
            self.audit()

    def test_actual_npz_period_checked(self):
        self.alter_npz(lambda a: a.update(meta=np.array("{'month': 1, 'years': [1991, 2000]}")))
        with self.assertRaisesRegex(ValueError, "source period"):
            self.audit()

    def test_summary_counts_checked(self):
        self.alter_json("summary", lambda x: x.update(successful=31))
        with self.assertRaisesRegex(ValueError, "successful"):
            self.audit()

    def test_column_missing_count_reconciled(self):
        self.alter_npz(lambda a: a["n_missing"].__setitem__(0, 1))
        with self.assertRaisesRegex(ValueError, r"valid \+ missing"):
            self.audit()

    def test_ledger_invalid_column_total_checked(self):
        self.alter_json("ledger", lambda x: x[0].update(invalid_columns=1))
        with self.assertRaisesRegex(ValueError, "invalid_columns total"):
            self.audit()

    def test_count_shapes_and_fractional_counts_rejected(self):
        self.alter_npz(lambda a: a.update(n_all=a["n_all"].astype(float)))
        with self.assertRaisesRegex(ValueError, "integer dtype"):
            self.audit()

    def test_above_below_overlap_and_moment_bounds_checked(self):
        self.alter_npz(lambda a: a.update(n_above=a["n_all"].copy(), n_below=np.ones((2, 1), dtype=int)))
        with self.assertRaisesRegex(ValueError, r"above \+ below"):
            self.audit()

    def test_moment_cannot_exceed_supported_counts(self):
        self.alter_npz(lambda a: a.update(s_all=a["n_all"].astype(float) + 1))
        with self.assertRaisesRegex(ValueError, "s_all exceeds"):
            self.audit()

    def test_duplicate_monthly_source_rejected(self):
        extra = self.root / "duplicate"
        extra.mkdir()
        (extra / "month_01.npz").write_bytes((self.root / "month_01" / "month_01.npz").read_bytes())
        with self.assertRaisesRegex(ValueError, "twelve unique"):
            self.audit()

    def test_monthly_height_windows_must_match(self):
        self.alter_npz(lambda a: a.update(lo=np.array([3]), hi=np.array([3])))
        with self.assertRaisesRegex(ValueError, "ids/lo/hi differ"):
            self.audit()


if __name__ == "__main__":
    unittest.main()
