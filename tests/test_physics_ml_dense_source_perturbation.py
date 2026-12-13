import unittest
import numpy as np
import pandas as pd
from scripts.physics_ml_dense_source_perturbation import fit_pair,predict_pair,FEATURES,FS,summarize

class DenseSourcePerturbationTest(unittest.TestCase):
    def test_only_source_targets_affect_fit(self):
        rng=np.random.default_rng(629)
        fs=FS[FEATURES[0]]
        a=pd.DataFrame(rng.uniform(0,1,(90,len(fs))),columns=fs)
        a["zone"]=[str(i%9) for i in range(90)]
        a["sparse_rate"]=np.where(np.arange(90)%3==0,.05,0.)
        a["ref_rate"]=np.where(np.arange(90)%2==0,.03,.01)
        a["observed_rate"]=a.ref_rate
        q=a.iloc[:5].copy()
        p=predict_pair(a,q,FEATURES[0],"exclude_target_zone")
        z=predict_pair(a,q.assign(ref_rate=.9,sparse_rate=.9,observed_rate=.9),FEATURES[0],"exclude_target_zone")
        np.testing.assert_allclose(p,z)
        self.assertEqual(p.shape,(5,2))
    def test_blocked_draws_remain_in_denominator(self):
        r=summarize([dict(status="ok",gain=.01,equal_zone_gain=.02,missing_lower=-.01),dict(status="blocked")])
        self.assertEqual(r["attempted"],2)
        self.assertEqual(r["blocked"],1)
        self.assertEqual(r["gain"]["positive"],1)
if __name__=="__main__":unittest.main()
