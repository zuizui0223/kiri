import unittest
import numpy as np
import pandas as pd
from scripts.physics_ml_shrinkage_audit import probability_mixtures,loss_identity,rank_delta

class ShrinkageAuditTest(unittest.TestCase):
    def test_matched_controls_and_missing(self):
        d=pd.DataFrame({"STATION":["a","a","b","b"],"fog":[0.,np.nan,1.,np.nan],
            "p_physics_calibrated":[.1,.3,.2,np.nan],"p_hgb":[.2,.4,.8,np.nan]})
        q=probability_mixtures(d,"hgb",.5,.02,True)
        np.testing.assert_allclose(q.physics_mix.iloc[:3],[.15,.35,.5])
        np.testing.assert_allclose(q.prior_mix.iloc[:3],[.11,.21,.41])
        np.testing.assert_allclose(q.site_mix.iloc[:3],[.2,.3,.5])
        np.testing.assert_allclose(q.mean_mix.iloc[:3],[.2,.3,.5])
        self.assertTrue(q.iloc[3][["pure","physics_mix","prior_mix","mean_mix","site_mix"]].isna().all())
        r=loss_identity(q[q.fog.notna()],"hgb",.5)
        self.assertAlmostEqual(r["gain_vs_ml"],r["weighted_disagreement"]-r["component_penalty"])
        z=probability_mixtures(d.assign(fog=1),"hgb",.5,.02,True)
        np.testing.assert_allclose(q.site_mix,z.site_mix,equal_nan=True)
    def test_rank_delta(self):
        r=rank_delta([3,2,1],[1,2,3],[1,2,3])
        self.assertAlmostEqual(r["delta"],2.)

if __name__=="__main__":unittest.main()
