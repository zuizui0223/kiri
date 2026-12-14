import unittest
import numpy as np
import pandas as pd
from scripts.physics_ml_antecedent_local import fit_score,margin,ranking,subset,summaries

class AntecedentLocalTests(unittest.TestCase):
    def test_antisymmetric_score(self):
        d=pd.DataFrame({"pair_id":["a","a","b","b"],"dT":[-2.,2.,-1.,1.],
            "dD":[-.2,.2,-.1,.1],"y":[1,0,1,0]})
        m=fit_score(d,["dT","dD"])
        x=margin(d,m)
        np.testing.assert_allclose(margin(d.assign(dT=-d.dT,dD=-d.dD),m),-x)
        np.testing.assert_allclose(ranking(x,d.y),ranking(-x,1-d.y))
        np.testing.assert_allclose(ranking([0,1,-1],[1,1,0]),[.5,1,1])
    def test_lag_support(self):
        d=pd.DataFrame(dict(lag1_ok=[True,True,False],lag3_ok=[False,True,True],
            dz=[1.,1.,1.],dT=[1.,2.,3.],dTd=[0.,1.,2.],dD=[1.,1.,1.],
            dCooling=[np.nan,.2,.3],dMoistening=[np.nan,.1,.1]))
        self.assertEqual(len(subset(d,False)),2)
        self.assertEqual(len(subset(d,True)),1)

if __name__=="__main__":unittest.main()
