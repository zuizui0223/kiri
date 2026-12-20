import unittest
import numpy as np
from kiri.contact import contact_states,partial_contact_stats
from kiri.obscuration import route_probabilities,exposure_by_support
class Test(unittest.TestCase):
    def test_partition(self):
        z=np.arange(0,1800,10)
        x=contact_states(z,500,1000,100,50)
        np.testing.assert_allclose(x["interior"]+x["edge_contact"]+x["near_noncontact"]+x["far_noncontact"],1)
        self.assertGreater(x["edge_contact"][50],x["interior"][50]*.1)
    def test_thin(self):
        x=contact_states(525,500,550,25,50)
        self.assertEqual(x["interior"],0)
        self.assertAlmostEqual(float(x["edge_contact"]),float(x["contact"]))
    def test_partial(self):
        x=partial_contact_stats([0,100,200,300],75,225,1)
        self.assertAlmostEqual(x["mean_area_fraction"],.5)
        self.assertEqual(x["p_partial"],1)
        self.assertAlmostEqual(x["p_any"],x["p_partial"]+x["p_all"])
    def test_masked_not_clear(self):
        p,s=route_probabilities(["satellite_supported","upper_cloud_obscured","unknown","no_data"],
                               [.3,.9,.9,.9],[.8,.6,.6,.6])
        np.testing.assert_allclose(p[:2],[.3,.6])
        self.assertTrue(np.isnan(p[2:]).all())
        e=exposure_by_support(p,[1,1,1,1],s)
        self.assertAlmostEqual(e["lower_hours"],.9)
        self.assertAlmostEqual(e["upper_hours"],2.9)
        self.assertEqual(e["unresolved_hours"],2)
        self.assertAlmostEqual(e["weather_only_expected_fog_hours"],.6)
    def test_uncalibrated_obscured(self):
        p,s=route_probabilities("upper_cloud_obscured",.9,np.nan)
        self.assertTrue(np.isnan(p));self.assertEqual(s,"unresolved")
if __name__=="__main__":unittest.main()
