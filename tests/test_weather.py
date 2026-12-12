import unittest
import numpy as np
from scripts.japan_weather_pilot import label,pressure_height
class TestWeather(unittest.TestCase):
    def test_metar(self):
        self.assertEqual(label(.5,"RJAA 010000Z 00000KT 0800 FG BKN002"),1)
        self.assertEqual(label(6.2,"RJAA 010000Z 00000KT 9999 BKN030"),0)
        self.assertTrue(np.isnan(label(.5,"RJAA 010000Z 00000KT 0800 BR")))
        self.assertTrue(np.isnan(label(6.2,"RJAA 010000Z 00000KT 9999 VCFG")))
        self.assertTrue(np.isnan(label(6.2,"M")))
    def test_pressure(self):
        p=[100000,90000,80000];z=[100,1000,2000]
        self.assertAlmostEqual(pressure_height(np.sqrt(90000*80000),p,z),1500)
        self.assertTrue(np.isnan(pressure_height(110000,p,z)))
        self.assertTrue(np.isnan(pressure_height(90000,p,[100,1000,900])))
if __name__=="__main__":unittest.main()
