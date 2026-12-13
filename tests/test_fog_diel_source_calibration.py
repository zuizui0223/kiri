import unittest
import numpy as np
import pandas as pd
from kiri.fog_diel_source_calibration import coherent,calibrate,error_partition,features
class SourceCalibrationTest(unittest.TestCase):
    def test_coherence(self):
        r=coherent([.1,.2],[.3,.1])
        np.testing.assert_allclose(r["contrast"],[.2,-.1])
        np.testing.assert_allclose(r["mean"],[.2,.15])
    def test_source_only(self):
        a=pd.DataFrame(dict(observed_day=np.linspace(0,.2,40),observed_night=np.linspace(0,.3,40),x=np.arange(40)))
        b=pd.DataFrame(dict(x=[3.,12.,31.]))
        q=calibrate(a,b,["x"])
        self.assertEqual(len(q["day"]),3)
        np.testing.assert_allclose(q["contrast"],q["night"]-q["day"])
        self.assertTrue(np.all((q["night"]>=0)&(q["night"]<=1)))
    def test_error_identity(self):
        z=error_partition([.1,.2],[.12,.19],[.09,.22],[.08,.25])
        np.testing.assert_allclose(z["total"],z["calendar"]+z["model"]+z["support"])
    def test_bad_profile(self):
        a=pd.DataFrame(dict(onset_only_day=[.1],onset_only_night=[.2],onset_only_mean=[.4],onset_only_contrast=[.1]))
        with self.assertRaises(ValueError):features(a)
if __name__=="__main__":unittest.main()
