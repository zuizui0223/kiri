import unittest
import numpy as np
from scripts.japan_weather_pilot import label,pressure_height,select_record
class TestWeather(unittest.TestCase):
    def test_metar(self):
        self.assertEqual(label(.5,"RJAA 010000Z 00000KT 0800 FG BKN002"),1)
        self.assertEqual(label(6.2,"RJAA 010000Z 00000KT 9999 BKN030"),0)
        self.assertTrue(np.isnan(label(.5,"RJAA 010000Z 00000KT 0800 BR")))
        self.assertTrue(np.isnan(label(6.2,"RJAA 010000Z 00000KT 9999 VCFG")))
        self.assertTrue(np.isnan(label(6.2,"M")))
    def test_temporal_selection(self):
        a=[s.split(":") for s in ["1:0:d=2024053118:LCDC:low cloud layer:6 hour fcst:",
           "2:10:d=2024053118:LCDC:low cloud layer:0-6 hour ave fcst:",
           "3:20:d=2024053118:PRES:low cloud bottom level:0-6 hour ave:"]]
        self.assertEqual(select_record(a,("LCDC","low cloud layer")),[0])
        self.assertEqual(select_record(a,("LCDC","low cloud layer"),True),[1])
        self.assertEqual(select_record(a,("PRES","low cloud bottom level"),True),[2])
    def test_pressure(self):
        p=[100000,90000,80000];z=[100,1000,2000]
        self.assertAlmostEqual(pressure_height(np.sqrt(90000*80000),p,z),1500)
        self.assertTrue(np.isnan(pressure_height(110000,p,z)))
        self.assertTrue(np.isnan(pressure_height(90000,p,[100,1000,900])))
if __name__=="__main__":unittest.main()
