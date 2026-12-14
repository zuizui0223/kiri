import unittest
import numpy as np
import pandas as pd
from scripts.physics_ml_context_gate import weight,context,add_mixture,fit_gate,PHYS

class ContextGateTests(unittest.TestCase):
    def test_closed_form_and_bounds(self):
        y=np.array([0.,1.])
        self.assertAlmostEqual(weight(y,[.2,.8],[0.,1.]),1.)
        self.assertAlmostEqual(weight(y,[0.,1.],[.2,.8]),0.)
        self.assertAlmostEqual(weight(y,[0.,1.],[0.,1.],prior=.37),.37)
        self.assertAlmostEqual(weight(y,[.2,.8],[0.,1.],prior=.5,penalty=.08),.75)
    def test_context_and_fallback(self):
        d=pd.DataFrame({"ELEVATION":[0,499,500,1499,1500,1800],
            "era5_lwc_at_2m":[np.nan,.01,np.nan,.01,np.nan,.01],
            "p_"+PHYS:[.1]*6,"p_hgb":[.5]*6})
        self.assertEqual(context(d).tolist(),["low:unbracketed","low:direct",
            "mid:unbracketed","mid:direct","high:unbracketed","high:direct"])
        gate={"global_weight":.25,"groups":{"high:direct":{"weight":1.}}}
        x=add_mixture(d,"hgb",gate)
        np.testing.assert_allclose(x.p_context_hgb,[.2,.2,.2,.2,.2,.5])
        np.testing.assert_allclose(x.p_global_hgb,[.2]*6)
        np.testing.assert_allclose(x.p_half_hgb,[.3]*6)
    def test_external_label_guard(self):
        d=pd.DataFrame({"slot":pd.to_datetime(["2019-01-01"],utc=True),"split":["cal"]})
        with self.assertRaises(ValueError):fit_gate(d,"hgb")

if __name__=="__main__":unittest.main()
