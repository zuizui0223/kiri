import unittest
import numpy as np
from kiri.japan_inverse_support import geometry,query_columns
class Support(unittest.TestCase):
    def test_vertical(self):
        h=np.array([[300,300,300,300,300],[100,100,100,100,100],[10,10,10,10,10]])
        v=np.array([[3.,3,3,3,3],[1,1,1,np.nan,1],[0,0,0,0,0]])
        q=query_columns(h,v,np.array([200,5,300,50,350]))
        self.assertAlmostEqual(q[0],2)
        self.assertTrue(np.isnan(q[1]))
        self.assertEqual(q[2],3)
        self.assertTrue(np.isnan(q[3:]).all())
        self.assertTrue(np.isnan(query_columns(h,v,np.array([200]*5),max_gap=100)).all())
    def test_geometry(self):
        d=geometry()
        self.assertFalse(d.cell_id.duplicated().any())
        self.assertEqual(d.groupby("region").split.nunique().max(),1)
        self.assertEqual(d.groupby("block").region.nunique().max(),1)
        self.assertEqual(d.groupby("block").split.nunique().max(),1)
        self.assertTrue(d.ix.mod(24).between(3,20).all())
        self.assertTrue(d.iy.mod(24).between(3,20).all())
if __name__=="__main__":unittest.main()
