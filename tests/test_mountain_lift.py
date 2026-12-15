import unittest
import numpy as np
from scripts.mountain_lift import classes,interpolate
from scripts.parcel_lcl import bolton,numerical

class LiftTest(unittest.TestCase):
    def test_classes(self):
        r=np.array([150,150,200,300,30,30,-100])
        c=np.array([150,150,200,300,50,500,0])
        lcl=np.array([0,0,200,300,60,100,150])
        cf=np.array([.05,0,0,0,0,0,0])
        valid=np.array([1,1,0,1,1,1,1],bool)
        source,sat,clear,short,ridge,net=classes(r,c,lcl,cf,valid)
        for a,ix in zip((source,sat,short,ridge,net),([0],[1],[4,6],[5],[3])):
            self.assertEqual(np.flatnonzero(a).tolist(),ix)
    def test_different_columns(self):
        ids=np.array([1,2,1441,1442])
        z=np.array([[[200,0],[250,50],[220,20],[240,40]]])
        val=(2*z+np.array([[[0],[1],[2],[3]]]))[...,None]*np.ones(4)
        out=interpolate((ids,z,val),0,np.array([1.25,1.25]),np.array([.5,.5]),np.array([110.,40.]))
        np.testing.assert_allclose(out[:,0],221.25)
        self.assertTrue(np.isnan(out[:,1]).all())
    def test_sat(self):
        t=np.array([290.,290.,290.]);q=np.array([.003,.009,.02])
        a=bolton(100000,t,q)
        self.assertTrue(a[0]>a[1]>a[2]==0)
        np.testing.assert_allclose(a,numerical(100000,t,q),atol=6)

class PairedHourTest(unittest.TestCase):
    def test_joint(self):
        from scripts.lift_joint import classify
        d=dict(clear=np.array([[1,1],[1,0],[1,1]],bool),
               net=np.array([[1,0],[1,0],[0,1]],bool),
               ridge=np.array([[0,1],[0,0],[1,0]],bool))
        mask,x,y=classify(d)
        self.assertEqual(mask[:,0].tolist(),[True,False,True])
        self.assertEqual(x[:,0].tolist(),[False,False,True])
        self.assertEqual(y[:,0].tolist(),[True,False,False])

    def test_pair_common_threshold(self):
        from scripts.lift_controls import screen
        d=dict(valid=np.array([[1,1],[1,1]],bool),lcl=np.array([[50,150],[100,100]]),
            cloud=np.array([[.01,.02],[0,.05]]),speed=np.ones((2,2)),rise=np.array([[90,120],[150,150]]),
            peak=np.array([[110,130],[150,150]]))
        mask,net,ridge,_,_=screen(d)
        self.assertEqual(mask[:,0].tolist(),[True,False])
        self.assertEqual(net.tolist(),[1,0])
        _,net,ridge,_,_=screen(d,common=True)
        self.assertEqual(net.tolist(),[0,1])
        self.assertEqual(ridge.tolist(),[1,0])
