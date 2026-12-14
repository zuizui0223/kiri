"""Leakage, matched support and daily-block checks for external MCI evaluation."""
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from kiri.mci_transfer import MODELS, TransferConfig
from scripts.mci_external_evaluate import (CASES, PREDICTIONS, ROOT, _metric,
    evaluate_external, main, paired_day_intervals, write_result)


CFG = replace(TransferConfig(), min_train_rows=8, min_train_class=2,
              hgb_max_iter=8, hgb_min_samples_leaf=4,
              hgb_grid=((7, 1.), (7, 10.)))


def row(station, region, time, i, region_index=0):
    return dict(station_id=station, region=region, time=time, slot=time,
        latitude=20. + region_index, longitude=40. + region_index,
        elevation_m=1500. + region_index * 100, y=int((i + region_index) % 3 == 0),
        raw_cf=.05 + (i % 9) / 12., height_above_model_m=150. + i * 7 + region_index * 30,
        is_day=bool(i % 2), temperature_k=270. + i % 6 + region_index,
        relative_humidity_water=.5 + (i % 7) * .08,
        saturation_deficit_water_pa=25. + (i % 6) * 80.,
        cloud_liquid_kg_kg=(i % 4) * 1e-5, cloud_ice_kg_kg=(i % 3) * 1e-6,
        omega_pa_s=(i % 3 - 1) * .2, thermodynamic_supported=True,
        thermodynamic_below_ground_weight=0.)


def training_panel():
    records = []
    for r, region in enumerate(['Alps', 'Taiwan', 'Tenerife', 'Andes']):
        for year in [1995, 2005, 2015, 2018]:
            for i in range(12):
                time = pd.Timestamp(f'{year}-06-01', tz='UTC') + pd.Timedelta(hours=i * 3)
                records.append(row('station-' + region, region, time, i, r))
    return pd.DataFrame(records)


def protocol():
    p = json.loads((ROOT / 'config/mci_external_validation_protocol.json').read_text())
    p['expected_training_rows'] = {CASES[0]: 96, CASES[1]: 84}
    p['bootstrap']['replicates'] = 20
    return p


def external_panel():
    p = protocol()
    records = []
    for year in p['evaluation_years']:
        for i in range(24):
            time = (pd.Timestamp(f'{year}-06-01', tz='UTC') + pd.Timedelta(days=i // 2)
                    + pd.Timedelta(hours=(i % 2) * 12))
            value = row(p['site']['station_id'], p['site']['region'], time, i)
            value.update({key: p['site'][key] for key in ['latitude', 'longitude', 'elevation_m']})
            value['y_strict'] = value['y']
            value['observed_temperature_c'] = 2. if i % 3 else -5.
            value['fm120_positive_bins'] = np.nan
            records.append(value)
    return pd.DataFrame(records)


class TestExternalEvaluation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.training = training_panel()
        cls.external = external_panel()
        cls.protocol = protocol()
        cls.baseline = evaluate_external(cls.training, cls.external,
                                         protocol=cls.protocol, config=CFG)

    def assert_fitting_identical(self, a, b):
        np.testing.assert_allclose(a.predictions[list(PREDICTIONS)], b.predictions[list(PREDICTIONS)],
                                   atol=1e-12, rtol=0, equal_nan=True)
        pd.testing.assert_frame_equal(a.fits, b.fits)
        pd.testing.assert_frame_equal(a.tuning, b.tuning)
        pd.testing.assert_frame_equal(a.training_domains, b.training_domains)

    def test_external_labels_years_and_measured_temperature_do_not_enter_fitting(self):
        changed = self.external.copy()
        changed['y'] = 1 - changed.y
        changed['y_strict'] = changed.y
        changed['observed_temperature_c'] += 1000
        # Even moving external slots into a development year must not append
        # them to the training pool. Month and declared daylight stay fixed.
        change_year = changed.slot.dt.year.eq(2017)
        for col in ('slot', 'time'):
            changed.loc[change_year, col] = changed.loc[change_year, col].map(lambda t: t.replace(year=1995))
        changed['year'] = 9999  # Derived from slot, never a supplied fit selector.
        result = evaluate_external(self.training, changed, protocol=self.protocol, config=CFG)
        self.assert_fitting_identical(self.baseline, result)
        pd.testing.assert_frame_equal(self.baseline.training_membership, result.training_membership)
        self.assertFalse(result.predictions.station_seen_in_training.any())
        self.assertEqual(result.metadata['n_external_outside_declared_years'], 24)

    def test_archived_holdout_labels_and_predictors_do_not_enter_fitting(self):
        changed = self.training.copy()
        heldout = changed.slot.dt.year.isin([2005, 2018])
        changed.loc[heldout, 'y'] = 1 - changed.loc[heldout, 'y']
        changed.loc[heldout, 'height_above_model_m'] = 1e8
        changed.loc[heldout, 'temperature_k'] = 1000
        result = evaluate_external(changed, self.external, protocol=self.protocol, config=CFG)
        self.assert_fitting_identical(self.baseline, result)
        self.assertTrue(result.fits.training_years_json.eq('[1995, 2015]').all())

    def test_cases_filter_only_training_and_retain_the_same_external_rows(self):
        result = self.baseline
        self.assertEqual(result.fits.n_train.tolist(), [96, 84])
        self.assertEqual(result.fits.n_case_excluded_training_rows.tolist(), [0, 12])
        membership = result.training_membership
        removed = membership.loc[membership.case_excluded]
        self.assertTrue(removed.region.eq('Alps').all())
        self.assertTrue(removed.year.eq(1995).all())
        self.assertTrue(removed.case.eq('exclude_alps_1995').all())
        a, b = [result.predictions.loc[result.predictions.case.eq(case)] for case in CASES]
        self.assertEqual(a.row_id.tolist(), b.row_id.tolist())
        np.testing.assert_equal(a.y.to_numpy(), b.y.to_numpy())
        np.testing.assert_equal(a.common_supported.to_numpy(), b.common_supported.to_numpy())
        self.assertFalse(result.metadata['release_ready'])
        self.assertTrue(result.metadata['one_site_not_region_validation'])

    def test_unknown_labels_and_unsupported_predictors_are_retained(self):
        changed = self.external.copy()
        changed.loc[0, ['y', 'y_strict']] = np.nan
        changed.loc[1, 'thermodynamic_supported'] = False
        changed.loc[2, 'cloud_liquid_kg_kg'] = np.nan
        changed.loc[3, 'y_strict'] = np.nan  # Failed strict positive stays unknown.
        self.assertEqual(changed.y.iloc[3], 1)
        result = evaluate_external(self.training, changed, protocol=self.protocol, config=CFG)
        pred = result.predictions.loc[result.predictions.case.eq(CASES[0])].set_index('row_id')
        self.assertTrue(pd.isna(pred.loc[0, 'y']))
        self.assertTrue(np.isfinite(pred.loc[0, list(PREDICTIONS)].to_numpy(float)).all())
        self.assertFalse(pred.loc[0, 'score_eligible_y'])
        self.assertTrue(pred.loc[[1, 2], list(PREDICTIONS)].isna().all().all())
        self.assertTrue(pd.isna(pred.loc[3, 'y_strict']))
        self.assertTrue(pred.loc[3, 'score_eligible_y'])
        self.assertFalse(pred.loc[3, 'score_eligible_y_strict'])
        self.assertEqual(len(result.predictions), 2 * len(changed))
        shared_counts = result.metrics.groupby(['case', 'target', 'period', 'stratum']).n_scored.nunique()
        self.assertTrue(shared_counts.eq(1).all())
        self.assertEqual(result.metadata['n_external_unknown_y'], 1)

    def test_station_overlap_duplicates_and_strict_false_negatives_are_rejected(self):
        changed = self.external.copy()
        changed['station_id'] = self.training.station_id.iloc[0]
        with self.assertRaisesRegex(ValueError, 'overlap'):
            evaluate_external(self.training, changed, protocol=self.protocol, config=CFG)
        duplicate = pd.concat([self.external, self.external.iloc[[0]]], ignore_index=True)
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            evaluate_external(self.training, duplicate, protocol=self.protocol, config=CFG)
        duplicate_time = self.external.copy()
        duplicate_time.loc[1, 'time'] = duplicate_time.loc[0, 'time']
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            evaluate_external(self.training, duplicate_time, protocol=self.protocol, config=CFG)
        duplicate_training = pd.concat([self.training, self.training.iloc[[0]]], ignore_index=True)
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            evaluate_external(duplicate_training, self.external, protocol=self.protocol, config=CFG)
        changed = self.external.copy()
        changed.loc[0, 'y_strict'] = 0
        with self.assertRaisesRegex(ValueError, 'manufacture negatives'):
            evaluate_external(self.training, changed, protocol=self.protocol, config=CFG)
        changed = self.external.copy()
        changed.loc[1, 'y_strict'] = np.nan
        with self.assertRaisesRegex(ValueError, 'preserve every primary negative'):
            evaluate_external(self.training, changed, protocol=self.protocol, config=CFG)

    def test_single_class_auc_and_average_precision_remain_undefined(self):
        sample = self.baseline.predictions.head(5).copy()
        sample['y'] = 1
        scores = _metric(sample, 'y', 'p_raw_cf', CFG.probability_clip)
        self.assertTrue(np.isnan(scores['roc_auc']))
        self.assertTrue(np.isnan(scores['pr_auc']))
        self.assertTrue(np.isfinite(scores['brier']))
        self.assertTrue(np.isfinite(scores['station_month_diel_mae']))

    def test_whole_day_bootstrap_preserves_unequal_block_sizes_and_minimum(self):
        records = []
        for d in range(10):
            for i in range(1 + d % 3):
                record = dict(slot=pd.Timestamp('2017-01-01', tz='UTC') + pd.Timedelta(days=d, hours=i), y=0.)
                record.update({'p_' + model: (.1 + d / 20 if model == 'logistic_thermo' else .2)
                               for model in MODELS})
                records.append(record)
        data = pd.DataFrame(records)
        result = paired_day_intervals(data, target='y', replicates=2000, seed=20261214, min_days=10)
        counts = np.array([1 + d % 3 for d in range(10)])
        differences = np.array([(.1 + d / 20) ** 2 - .2 ** 2 for d in range(10)])
        draws = np.random.default_rng(20261214).integers(0, 10, size=(2000, 10))
        expected = np.quantile((counts * differences)[draws].sum(axis=1) / counts[draws].sum(axis=1), [.025, .975])
        np.testing.assert_allclose(result['raw_cf', 'logistic_thermo'][:2], expected, atol=1e-15)
        small = data.loc[data.slot.dt.day.lt(10)]
        lo, hi, days = paired_day_intervals(small, target='y', min_days=10)['raw_cf', 'logistic_thermo']
        self.assertEqual(days, 9)
        self.assertTrue(np.isnan(lo) and np.isnan(hi))

    def test_output_hashes_unknowns_and_frozen_input_guard(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            result = deepcopy(self.baseline)
            write_result(result, out)
            summary = json.loads((out / 'summary.json').read_text())
            self.assertEqual(set(summary['output_sha256']), {
                'predictions.csv.gz', 'fits.csv', 'inner_tuning.csv', 'metrics.csv',
                'paired_metrics.csv', 'ascertainment.csv', 'training_membership.csv', 'training_domains.csv'})
            self.assertFalse(summary['model_artifacts_saved'])
            archive = out / 'wrong.csv'
            archive.write_text('wrong archive\n')
            p = out / 'protocol.json'
            p.write_text(json.dumps(self.protocol))
            with self.assertRaisesRegex(ValueError, 'frozen archived SHA256'):
                main(['--training-panel', str(archive), '--external-panel', str(archive),
                      '--protocol', str(p), '--out', str(out / 'rejected')])


if __name__ == '__main__':
    unittest.main()
