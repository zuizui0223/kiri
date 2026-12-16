import csv
import unittest
from pathlib import Path
import numpy as np
from lee_obs.kyushu.sequence import windows


class TestKyushuSequence(unittest.TestCase):
    def test_windows(self):
        mask = np.array([[1,1,0],[1,0,0],[1,1,0],[1,1,0]],bool)
        np.testing.assert_array_equal(windows(mask,2),[3,1,0])
        np.testing.assert_array_equal(windows(mask,4),[1,0,0])
        np.testing.assert_array_equal(windows(~mask,3),[0,0,2])

    def test_scores(self):
        path = Path(__file__).resolve().parents[1]/'lee_obs/kyushu/results.csv'
        with path.open() as stream:
            data=list(csv.DictReader(stream))
        for r in data:
            self.assertAlmostEqual(float(r['gain_pct']),100*(1-float(r['loss1'])/float(r['loss0'])),4)
        mainland={(r['scenario'],r['ref'],r['model']):r for r in data if r['region']=='Kyushu'}
        self.assertEqual(len(mainland),224)
        prior=mainland['pooled','hours','gaps']
        self.assertEqual((prior['n'],prior['recorded']),('3875','582'))
        self.assertAlmostEqual(float(prior['auc0']),.76308800,6)
        self.assertAlmostEqual(float(prior['loss0']),.35711907,6)
