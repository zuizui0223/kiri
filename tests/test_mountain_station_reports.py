import unittest
from datetime import datetime,timedelta,timezone
from scripts.mountain_station_reports import runs,freq

def series(s):
    rows=[]
    for i,x in enumerate(s):
        t=datetime(2019,1,1,tzinfo=timezone.utc)+timedelta(hours=i)
        rows.append(dict(fog='' if x=='?' else x+'.0',time=str(t),slot=str(t),t=t))
    return rows

class TestMountainReports(unittest.TestCase):
    def test_unknown(self):
        f=freq(series('???'))
        self.assertEqual((f['rate'],f['lower'],f['upper']),(None,0,1))
    def test_edges(self):
        rr=runs(series('11?1010'))
        self.assertEqual([(r['left'],r['right'],r['span_min']) for r in rr],
                         [('year_boundary','unknown',60),('unknown','negative',0),('negative','negative',0)])
    def test_clock_gap(self):
        rows=series('0110')
        rows[1]['t']-=timedelta(minutes=20)
        rows[2]['t']+=timedelta(minutes=20)
        self.assertEqual([r['reports'] for r in runs(rows)],[1,1])
