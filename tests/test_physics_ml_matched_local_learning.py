import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from scripts.physics_ml_matched_local_learning import predictions,VAR,NAMES

class MatchedLocalLearningTest(unittest.TestCase):
    def test_predictions_use_requested_domain_and_fixed_shrinkage(self):
        d=pd.DataFrame(dict(STATION=["a","b"],slot=pd.to_datetime(["2017-01-03","2017-01-04"],utc=True),
            surface_t_K=[270.,271.],surface_depression_K=[3.,4.],wind10_ms=[2.,3.],
            obs_t_K=[275.,276.],obs_depression_K=[.5,1.],obs_wind_ms=[1.,1.5]))
        models={k:k for k in NAMES}
        def fake(m,q):
            return q.surface_depression_K.to_numpy()/10+q.wind10_ms.to_numpy()/100
        with patch("scripts.physics_ml_matched_local_learning.predict",side_effect=fake):
            a=predictions(d,models,.02)
            b=predictions(d.assign(fog=[0,1]),models,.02)
        for k in NAMES:
            np.testing.assert_allclose(a[k],b[k])
            np.testing.assert_allclose(a["half_"+k],.5*a[k]+.01)
        np.testing.assert_allclose(a.surface_matched_native,[.32,.43])
        np.testing.assert_allclose(a.surface_matched_local_thermo,[.07,.13])
        np.testing.assert_allclose(a.surface_matched_local_all,[.06,.115])
        self.assertEqual(len(VAR),3)
if __name__=="__main__":unittest.main()
