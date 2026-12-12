import unittest
import numpy as np
from kiri.core import contact_probability, liquid_water_path, exposure, allocate_area_fraction
class TestCore(unittest.TestCase):
    def test_contact(self):
        z=np.array([0,500,1000,1500,2000])
        p=contact_probability(z,500,1500,100)
        self.assertGreater(p[2],.999)
        self.assertAlmostEqual(p[1],.5,places=6)
        self.assertLess(p[4],1e-5)
        self.assertTrue(np.isnan(contact_probability(1000,1500,500,100)))
        self.assertTrue(np.isnan(contact_probability(1000,500,1500,0)))
    def test_lwp(self):
        self.assertAlmostEqual(float(liquid_water_path(10,15,True)),100.)
        self.assertTrue(np.isnan(liquid_water_path(10,15,False)))
    def test_exposure(self):
        e=exposure([.5,np.nan,1],[1,1,1])
        self.assertAlmostEqual(e['frequency_observed'],.75)
        self.assertAlmostEqual(e['coverage'],2/3)
        self.assertEqual(e['lower_hours'],1.5)
        self.assertEqual(e['upper_hours'],2.5)
        self.assertTrue(np.isnan(exposure([np.nan],[1])['frequency_observed']))
    def test_allocation(self):
        w=[1,2,4]
        p=allocate_area_fraction(.27,[-2,0,2],w)
        self.assertAlmostEqual(np.average(p,weights=w),.27)
        self.assertTrue(np.all(np.diff(p)>0))
        self.assertTrue(np.all(allocate_area_fraction(0,[1,2])==0))
if __name__=='__main__': unittest.main()
