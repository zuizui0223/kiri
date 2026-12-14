import copy
import importlib
import json
import pathlib
import tempfile
import unittest

import pandas as pd


class FrozenResponseInputs(unittest.TestCase):
    def module(self):
        try:
            return importlib.import_module('scripts.uk_poms_conditional_response')
        except ModuleNotFoundError:
            self.fail('conditional response runner not implemented')

    def test_weather_must_match_every_archived_raw_hash_and_key(self):
        m = self.module()
        previous = pd.DataFrame([dict(station='001', year=2020, source_sha256='a', legacy_six_hour_replayed=True),
                                 dict(station='002', year=2021, source_sha256='b', legacy_six_hour_replayed=None)])
        q = pd.Series([0.0, 1.0])
        got = [(dict(station='001', year=2020, source_sha256='a',
                     status='acquired_geometry_checked', legacy_six_hour_replayed=True), q),
               (dict(station='002', year=2021, source_sha256='b',
                     status='acquired_geometry_checked', legacy_six_hour_replayed=None), q)]
        self.assertEqual(set(m.checked_hourly(got, previous)), {('001', 2020), ('002', 2021)})
        for change in ('sha', 'missing', 'duplicate', 'unavailable', 'swapped_legacy_roster'):
            trial = copy.deepcopy(got)
            if change == 'sha':
                trial[1][0]['source_sha256'] = 'different'
            elif change == 'missing':
                trial.pop()
            elif change == 'duplicate':
                trial.append(trial[0])
            elif change == 'unavailable':
                trial[0] = (trial[0][0], None)
            else:
                trial[0][0]['legacy_six_hour_replayed'] = None
                trial[1][0]['legacy_six_hour_replayed'] = True
            with self.subTest(change=change), self.assertRaises(ValueError):
                m.checked_hourly(trial, previous)

    def test_replay_allows_only_float_roundoff_not_structure_or_count_changes(self):
        m = self.module()
        original = dict(count=78, hours=1592.0166666666664, checks=[True, None])
        m.assert_replay(dict(original, hours=1592.0166666666667), original)
        for trial in (dict(original, count=79), dict(original, checks=[False, None]),
                      dict(original, hours=float('nan')), dict(original, added=1)):
            with self.assertRaises(ValueError):
                m.assert_replay(trial, original)

    def test_new_attempt_invalidates_stale_success_before_any_preflight(self):
        m = self.module()
        with tempfile.TemporaryDirectory() as temporary:
            out = pathlib.Path(temporary)
            (out / 'summary.json').write_text('{"status":"primary_finite"}')
            (out / 'model_specification.json').write_text('{"old":"specification"}')
            m.initialize_output(out)
            self.assertEqual(json.loads((out / 'summary.json').read_text())['status'], 'incomplete_preflight')
            self.assertFalse((out / 'model_specification.json').exists())


if __name__ == '__main__':
    unittest.main()
