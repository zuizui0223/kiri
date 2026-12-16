"""Dry-profile extraction tests independent of the parcel outputs."""
import unittest
import numpy as np
from scripts.lee_transfer_data import terrain_features,BASIC,SUMMARY,ORDER,LABEL,NAMES

class TransferTests(unittest.TestCase):
    def test_same_heights_different_order(self):
        a=np.interp(np.arange(51),[0,10,20,30,40,50],[0,150,400,50,150,500])
        b=a.copy()
        b[10:41]=a[10:41][::-1]
        summary,order=terrain_features(np.stack([a,b]),np.array([220.,220.]))
        np.testing.assert_allclose(np.array(summary)[:,0],np.array(summary)[:,1])
        np.testing.assert_array_equal(order[0],[350,250])
        np.testing.assert_array_equal(order[3],[1000,1000])
        self.assertEqual(len(NAMES),len(set(NAMES)))
        self.assertFalse(set(BASIC+SUMMARY+ORDER)&set(LABEL))
    def test_monotonic(self):
        z=np.arange(51)[None,:]*10.
        _,ordered=terrain_features(z,np.array([300.]))
        np.testing.assert_array_equal(np.array(ordered)[:,0],np.zeros(6))
