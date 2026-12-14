"""Tests for endpoint separation, external leakage, sampling and paired support."""
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from kiri import mci
from kiri.mci_calibration import _prepare_panel
from kiri.mci_transfer import TransferConfig, _features, _training_hash
from scripts.mci_dwd_transfer import (CASES, ENDPOINTS, PREDICTIONS, ROOT, TARGETS,
    bootstrap_difference, evaluate, load_protocol, sample, select_training,
    source_receipt_hashes, training_visibility_labels, verify_source_receipt, write_tables)


CFG = replace(TransferConfig(), min_train_rows=8, min_train_class=2,
              hgb_max_iter=8, hgb_min_samples_leaf=4, hgb_grid=((7, 1.), (7, 10.)))


def feature_row(station, region, time, i, r=0):
    y = float((i+r) % 3 == 0)
    return dict(station_id=station, region=region, time=time, slot=time,
        latitude=20.+r, longitude=40.+r, elevation_m=1500.+100*r, y=y,
        visibility_m=500. if y else 5000., visibility_qc='1',
        raw_cf=.05+(i%9)/12., height_above_model_m=150.+7*i+30*r, is_day=bool(i%2),
        temperature_k=270.+i%6+r, relative_humidity_water=.5+(i%7)*.08,
        saturation_deficit_water_pa=25.+(i%6)*80., cloud_liquid_kg_kg=(i%4)*1e-5,
        cloud_ice_kg_kg=(i%3)*1e-6, omega_pa_s=(i%3-1)*.2,
        thermodynamic_supported=True, thermodynamic_below_ground_weight=0.)


def inputs():
    protocol = load_protocol(ROOT/'config/mci_dwd_transfer_protocol.json')
    protocol['bootstrap']['replicates'] = 20
    train = []
    for r, region in enumerate(['Alps', 'Taiwan', 'Tenerife', 'Andes']):
        for year in (1995, 2005, 2015, 2018):
            for i in range(12):
                time = pd.Timestamp(f'{year}-06-01', tz='UTC')+pd.Timedelta(hours=3*i)
                record = feature_row('station-'+region, region, time, i, r)
                if i % 4 == 0:
                    record['y'] = np.nan  # measured visibility retained despite unreported weather
                train.append(record)
    train = pd.DataFrame(train)
    prepared, _ = _prepare_panel(train)
    features = _features(prepared, CFG)
    protocol['expected_training'] = {}
    for endpoint in ENDPOINTS:
        for case in CASES:
            selected, _, _ = select_training(prepared, features, endpoint, case, CFG)
            protocol['expected_training'][endpoint+'|'+case] = dict(n=len(selected),
                positive=int(selected.y.sum()), membership_sha256=_training_hash(selected))
    site = protocol['site']; external = []
    for i in range(24):
        time = pd.Timestamp('2020-06-01', tz='UTC')+pd.Timedelta(days=i//2, hours=(i%2)*12)
        record = feature_row(site['station_id'], site['region'], time, i)
        record.update({name: site[name] for name in ('latitude', 'longitude', 'elevation_m')})
        record.update(visibility_method='I', height_query_supported=True,
            y_low_visibility_qn3=record['y'], y_confirmed_fog_qn3=record['y'])
        external.append(record)
    return train, pd.DataFrame(external), protocol


def source_calendar(protocol):
    site = protocol['site']
    time = pd.date_range('2020-01-01', '2021-01-01', freq='h', inclusive='left', tz='UTC')
    data = pd.DataFrame(dict(time=time, station_id=site['station_id'], region=site['region'],
        latitude=site['latitude'], longitude=site['longitude'], measurement_elevation_m=site['elevation_m'],
        height_query_supported=True, visibility_method='I', qn_visibility=3,
        y_low_visibility_qn3=0., y_confirmed_fog_qn3=0.,
        y_low_visibility_qn10=np.nan, y_confirmed_fog_qn10=np.nan))
    return data


class TestDWDTransfer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train, cls.external, cls.protocol = inputs()
        cls.tables, cls.summary = evaluate(cls.train, cls.external, cls.protocol, CFG, sampled_observations=cls.external)

    def assert_fits_equal(self, tables):
        for name in ('fits.csv', 'inner_tuning.csv', 'training_domains.csv', 'training_membership.csv'):
            pd.testing.assert_frame_equal(tables[name], self.tables[name])
        np.testing.assert_allclose(tables['predictions.csv.gz'][list(PREDICTIONS)],
            self.tables['predictions.csv.gz'][list(PREDICTIONS)], rtol=0, atol=1e-12, equal_nan=True)

    def test_external_labels_and_measured_visibility_cannot_enter_fitting(self):
        changed = self.external.copy()
        changed['y'] = 1-changed.y
        changed[TARGETS[0]] = changed.y; changed[TARGETS[1]] = np.nan
        changed['visibility_m'] = 99999.
        tables, _ = evaluate(self.train, changed, self.protocol, CFG, sampled_observations=changed)
        self.assert_fits_equal(tables)
        self.assertFalse(tables['predictions.csv.gz'].station_seen_in_training.any())

    def test_old_holdout_data_do_not_enter_fit_or_inner_selection(self):
        changed = self.train.copy()
        holdout = changed.slot.dt.year.isin([2005, 2018])
        changed.loc[holdout, 'y'] = 1-changed.loc[holdout, 'y']
        changed.loc[holdout, 'visibility_m'] = np.where(changed.loc[holdout, 'y'].eq(1), 500., 5000.)
        changed.loc[holdout, 'temperature_k'] = 2000.
        tables, _ = evaluate(changed, self.external, self.protocol, CFG, sampled_observations=self.external)
        self.assert_fits_equal(tables)
        self.assertTrue(tables['fits.csv'].training_years_json.eq('[1995, 2015]').all())

    def test_original_target_is_unchanged_and_unknowns_are_not_clear(self):
        before = self.train.copy(deep=True)
        labels = training_visibility_labels(self.train)
        self.assertTrue(labels[self.train.y.notna()].eq(self.train.loc[self.train.y.notna(), 'y']).all())
        self.assertGreater(labels.notna().sum(), self.train.y.notna().sum())
        pd.testing.assert_frame_equal(self.train, before)
        changed = self.train.copy(); changed.loc[0, 'visibility_m'] = np.nan
        self.assertTrue(pd.isna(training_visibility_labels(changed).iloc[0]))
        changed.loc[1, 'visibility_qc'] = '3'
        with self.assertRaisesRegex(ValueError, 'conflict'):
            training_visibility_labels(changed)

    def test_unknown_external_labels_receive_predictions_but_no_scores(self):
        changed = self.external.copy()
        changed.loc[0, ['y', *TARGETS]] = np.nan
        changed.loc[1, 'thermodynamic_below_ground_weight'] = .01
        tables, summary = evaluate(self.train, changed, self.protocol, CFG, sampled_observations=changed)
        pred = tables['predictions.csv.gz']
        self.assertTrue(np.isfinite(pred.loc[pred.row_id.eq(0), list(PREDICTIONS)]).all().all())
        self.assertTrue(pred.loc[pred.row_id.eq(1), list(PREDICTIONS)].isna().all().all())
        counts = tables['metrics.csv'].groupby(['target', 'stratum']).n_scored.nunique()
        self.assertTrue(counts.eq(1).all())
        self.assertEqual(summary['n_global_prediction_supported'], 23)
        self.assertFalse(summary['release_ready'])

    def test_registration_membership_and_method_fail_closed(self):
        changed = deepcopy(self.protocol)
        changed['expected_training'][ENDPOINTS[0]+'|'+CASES[0]]['membership_sha256'] = 'bad'
        with self.assertRaisesRegex(ValueError, 'membership'):
            evaluate(self.train, self.external, changed, CFG, sampled_observations=self.external)
        changed_panel = self.external.copy(); changed_panel.loc[0, 'visibility_method'] = 'P'
        with self.assertRaisesRegex(ValueError, 'height support'):
            evaluate(self.train, changed_panel, self.protocol, CFG, sampled_observations=changed_panel)
        changed_panel = self.external.copy(); changed_panel.loc[0, 'elevation_m'] -= 23
        with self.assertRaisesRegex(ValueError, 'height mismatch'):
            evaluate(self.train, changed_panel, self.protocol, CFG, sampled_observations=changed_panel)

    def test_exact_calendar_sampling_never_replaces_missing_or_unknown_slots(self):
        data = source_calendar(self.protocol)
        slots = mci.slots([2020]).tz_localize('UTC')
        first = data.time.eq(slots[0]); second = data.time.eq(slots[1])
        data.loc[first, list(TARGETS)] = np.nan
        data.loc[second, ['measurement_elevation_m']] = np.nan
        data.loc[second, 'height_query_supported'] = False
        data.loc[second, 'visibility_method'] = 'P'
        obs, calendar, coverage, report = sample(data, self.protocol)
        self.assertEqual(report['n_calendar'], 8784)
        self.assertEqual(len(calendar), 384); self.assertEqual(len(obs), 383)
        self.assertTrue(obs.loc[obs.slot.eq(slots[0]), 'y'].isna().all())
        self.assertFalse(obs.slot.eq(slots[1]).any())
        strict = coverage.loc[coverage.target.eq('y_low_visibility_qn10') & coverage.scope.eq('all_calendar') & coverage.month.eq('all')]
        self.assertEqual(strict.n_known.iloc[0], 0)
        self.assertEqual(strict.upper_frequency.iloc[0], 1.)
        with self.assertRaisesRegex(ValueError, 'complete 8784'):
            sample(data.iloc[1:], self.protocol)

    def test_human_measurements_cannot_inherit_instrument_height(self):
        data = source_calendar(self.protocol); data.loc[0, 'visibility_method'] = 'P'
        with self.assertRaisesRegex(ValueError, 'human observations'):
            sample(data, self.protocol)

    def test_dropped_rows_and_changed_source_labels_fail_ledger_reconciliation(self):
        with self.assertRaisesRegex(ValueError, 'exact sampled observation ledger'):
            evaluate(self.train, self.external.iloc[1:], self.protocol, CFG,
                     sampled_observations=self.external)
        changed = self.external.copy(); changed.loc[0, ['y', *TARGETS]] = np.nan
        with self.assertRaisesRegex(ValueError, 'altered source observations'):
            evaluate(self.train, changed, self.protocol, CFG, sampled_observations=self.external)
        changed = self.external.copy(); changed.loc[0, 'is_day'] = not bool(changed.loc[0, 'is_day'])
        with self.assertRaisesRegex(ValueError, 'is_day'):
            evaluate(self.train, changed, self.protocol, CFG, sampled_observations=self.external)

    def test_normalized_source_file_and_provenance_must_match_receipt(self):
        import hashlib
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'calendar.csv.gz'; path.write_bytes(b'fixed original bytes')
            receipt = source_receipt_hashes()
            receipt['outputs'] = {'hourly_observations.csv.gz': {'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}}
            verify_source_receipt(receipt, path)
            path.write_bytes(b'changed bytes')
            with self.assertRaisesRegex(ValueError, 'calendar differs'):
                verify_source_receipt(receipt, path)
            receipt['source_manifest_sha256'] = 'changed'
            with self.assertRaisesRegex(ValueError, 'provenance differs'):
                verify_source_receipt(receipt, path)

    def test_whole_day_bootstrap_keeps_unequal_block_sizes(self):
        rows = []
        for d in range(10):
            for h in range(1+d%3):
                rows.append(dict(slot=pd.Timestamp('2020-01-01', tz='UTC')+pd.Timedelta(days=d, hours=h),
                                 y=0., a=.2, b=.1+d/20))
        data = pd.DataFrame(rows)
        settings = dict(replicates=2000, random_state=20261214, min_days=10)
        result = bootstrap_difference(data, 'y', 'a', 'b', settings)
        counts = np.array([1+d%3 for d in range(10)])
        delta = np.array([(.1+d/20)**2-.2**2 for d in range(10)])
        draws = np.random.default_rng(20261214).integers(0, 10, size=(2000, 10))
        expected = np.quantile((delta*counts)[draws].sum(axis=1)/counts[draws].sum(axis=1), [.025, .975])
        np.testing.assert_allclose(result[:2], expected, atol=1e-15)
        self.assertTrue(np.isnan(bootstrap_difference(data.iloc[:2], 'y', 'a', 'b', settings)[0]))

    def test_output_hashes_and_no_release(self):
        with tempfile.TemporaryDirectory() as directory:
            write_tables(directory, self.tables, deepcopy(self.summary))
            summary = json.loads((Path(directory)/'summary.json').read_text())
            self.assertEqual(len(summary['output_sha256']), 8)
            self.assertFalse(summary['original_fog_labels_overwritten'])
            self.assertFalse(summary['validated_90m_resolution'])


if __name__ == '__main__':
    unittest.main()
