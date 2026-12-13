import unittest
import numpy as np
import pandas as pd
from scripts.physics_ml_dense_reference_influence import fixed_predict, NAMES, FS, equal_zone_interval

class Constant:
    def __init__(self,v):self.v=v
    def predict(self,x):return np.full(len(x),self.v)

class DenseReferenceInfluenceTest(unittest.TestCase):
    def test_frozen_zone_models_and_label_isolation(self):
        q=pd.DataFrame({k:[1.,2.,3.] for k in set(sum(FS.values(),[]))})
        q["zone"]=["a","b","c"]
        q["ref_rate"]=[.1,.2,.3]
        bundle={"models":{k:Constant(.2) for k in NAMES},
                "byzone":{"a":{k:Constant(.3) for k in NAMES}}}
        a=fixed_predict(q,bundle,"all_source")
        b=fixed_predict(q,bundle,"exclude_target_zone")
        c=fixed_predict(q.assign(ref_rate=[.9,.8,.7]),bundle,"exclude_target_zone")
        np.testing.assert_allclose(a[NAMES],.04)
        np.testing.assert_allclose(b[NAMES].iloc[0],.09)
        np.testing.assert_allclose(b[NAMES].iloc[1:],.04)
        np.testing.assert_allclose(b[NAMES],c[NAMES])
    def test_equal_zone_interval_constant(self):
        q=pd.DataFrame({"zone":["a","a","b","c","c"]})
        np.testing.assert_allclose(equal_zone_interval(q,np.full(len(q),.002)),[.002,.002])

if __name__=="__main__":unittest.main()
