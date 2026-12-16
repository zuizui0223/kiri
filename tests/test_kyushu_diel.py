import csv
import unittest
from pathlib import Path
from xml.etree import ElementTree

ROOT=Path(__file__).resolve().parents[1]/'lee_obs/normals'


def table(name):
    with (ROOT/name).open() as stream:
        return list(csv.DictReader(stream))


class DielTests(unittest.TestCase):
    def test_cells(self):
        rows=table('diel.csv')
        self.assertEqual(len(rows),198)
        keys=set()
        base={}
        for r in rows:
            k=(r['scenario'],r['family'],r['alt'])
            key=k+(r['ref'],r['model'])
            self.assertNotIn(key,keys)
            keys.add(key)
            support=(r['n'],r['recorded'],r['blocks'])
            self.assertEqual(base.setdefault(k,support),support)
        old=table('results.csv')
        for alt,tag in [('0','strict'),('500','upland'),('750','higher')]:
            before=next(x for x in old if x['scenario']==tag and x['region']=='Kyushu'
                        and x['model']=='contrast')
            after=next(x for x in rows if x['scenario']=='single' and x['family']=='Hymenophyllaceae'
                       and x['alt']==alt and x['model']=='contrast')
            for field in ['n','recorded','auc1','gain']:
                self.assertAlmostEqual(float(before['positive' if field=='recorded' else field]),float(after[field]),6)

    def test_matched_difference(self):
        for d in table('diel_difference.csv'):
            rows=[r for r in table('diel.csv') if r['scenario']=='shared_'+d['other']]
            self.assertEqual(len(rows),2)
            self.assertTrue(all(r['n']==d['cells'] and r['blocks']==d['blocks'] for r in rows))
            gains={r['family']:float(r['gain']) for r in rows}
            self.assertAlmostEqual(gains['Hymenophyllaceae']-gains[d['other']],float(d['gain_difference']),6)
        self.assertEqual(len(ElementTree.parse(ROOT/'diel.svg').findall('.//{*}circle')),9)
