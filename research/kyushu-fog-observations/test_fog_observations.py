import unittest
from fog_observations import interpret

class Labels(unittest.TestCase):
    def label(self,d):
        return interpret(d)['label']
    def test_local_fog_not_mist_or_bad_quality(self):
        self.assertEqual(self.label({'VIS':'000099,1,N,1','AW1':'30,1'}),'fog')
        self.assertEqual(self.label({'VIS':'000500,3,N,1','AW1':'30,1'}),'unknown_visibility')
        self.assertEqual(self.label({'VIS':'000500,1,N,1','MW1':'41,1'}),'low_visibility_unknown_cause')
        self.assertEqual(self.label({'VIS':'001000,1,N,1','MW1':'42,1'}),'unknown_fog_visibility_conflict')
    def test_preceding_rain_is_not_concurrent(self):
        a=interpret({'VIS':'000900,1,N,1','AW1':'30,1','AA1':'01,0002,0,1'})
        self.assertEqual((a['label'],a['preceding_1h_precip_mm']),('fog',.2))
    def test_concurrent(self):
        self.assertEqual(self.label({'VIS':'000900,1,N,1','AW1':'30,1','AW2':'61,1'}),'fog_with_precipitation')
        self.assertEqual(self.label({'VIS':'000900,1,N,1','MW1':'61,1'}),'low_visibility_with_precipitation')
    def test_station_id_is_not_fog(self):
        self.assertEqual(self.label({'VIS':'005000,1,N,1','REPORT_TYPE':'FM-15','REM':'METAR RJFG 200030Z 24004KT 5000 NSC 10/08 Q1014 RMK FG='}),'non_fog_visibility')
    def test_prevailing_METAR_fog(self):
        self.assertEqual(self.label({'VIS':'000500,1,N,1','REPORT_TYPE':'FM-15','REM':'METAR RJFG 200030Z 24004KT 0500 -RA FG VV002 10/10 Q1014'}),'fog_with_precipitation')

if __name__=='__main__':unittest.main()
