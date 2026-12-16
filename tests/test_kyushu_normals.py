import csv
from pathlib import Path
import unittest

ROOT=Path(__file__).resolve().parents[1]/'lee_obs/normals'


class NormalResults(unittest.TestCase):
    def test_nested(self):
        with (ROOT/'results.csv').open() as stream:
            rows=list(csv.DictReader(stream))
        self.assertEqual(len(rows),216)
        known={}
        for r in rows:
            self.assertAlmostEqual(float(r['gain']),100*(1-float(r['loss1'])/float(r['loss0'])),4)
            for i,k in enumerate(['ref','model']):
                key=r['scenario'],r['region'],r[k]
                val=r['n'],r['positive'],r[f'loss{i}'],r[f'auc{i}']
                self.assertEqual(known.setdefault(key,val),val)
        self.assertEqual(known['strict','Kyushu','full'][:2],('905','203'))
        self.assertEqual(known['upland','Kyushu','full'][:2],('574','142'))

    def test_overlap(self):
        with (ROOT/'overlap.csv').open() as stream:
            rows=list(csv.DictReader(stream))
        self.assertEqual(len(rows),30)
        for r in rows:
            self.assertIn(int(r['n']),[574,905])
            self.assertGreaterEqual(float(r['mae']),0)
            self.assertLessEqual(float(r['r2']),1)
