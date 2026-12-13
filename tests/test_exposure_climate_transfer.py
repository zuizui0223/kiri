import unittest
import numpy as np
import pandas as pd
from kiri.exposure_climate_transfer import transfer

class ExposureClimateTransferTest(unittest.TestCase):
    def frames(self):
        def make(prefix):
            return pd.DataFrame(dict(STATION=[prefix+str(i) for i in range(40)],block=[prefix+str(i) for i in range(40)],
                  zone=np.repeat(list("ABCDE"),8),x=np.linspace(0,1,40),y=np.linspace(.001,.05,40)))
        return make("train"),make("test")
    def test_target_labels_not_used(self):
        a,b=self.frames()
        for exclude in (False,True):
            r,q=transfer(a,b,"y",{"basic":["x"]},exclude)
            self.assertTrue(r["gate"])
            b2=b.copy();b2["y"]=.9-b2.y
            _,v=transfer(a,b2,"y",{"basic":["x"]},exclude)
            np.testing.assert_allclose(q.pred_basic,v.pred_basic)
            np.testing.assert_allclose(q.pred_constant,v.pred_constant)
    def test_block_overlap(self):
        a,b=self.frames();b.loc[0,"block"]=a.loc[0,"block"]
        with self.assertRaises(ValueError):transfer(a,b,"y",{"basic":["x"]},False)
if __name__=="__main__":unittest.main()
