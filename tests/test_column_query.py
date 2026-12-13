import unittest
import numpy as np
from kiri.column_query import common_height_query
from kiri.tile_query import query
class Test(unittest.TestCase):
    def test_equivalence(self):
        h=np.array([[400,600,400],[200,200,np.nan],[100,100,100]],float)
        c=np.array([[.9,.1,.3],[.5,.2,.3],[.1,.3,.3]])
        z=np.array([50,100,125,200,300,400,600,700],float)
        a=common_height_query(h,c,z)
        b=np.column_stack([query(h[:,i][::-1],c[:,i][::-1],z) for i in range(h.shape[1])])
        np.testing.assert_allclose(a,b,equal_nan=True,rtol=1e-6,atol=1e-7)
if __name__=="__main__":unittest.main()
