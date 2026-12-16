import unittest
import numpy as np
from scripts.mountain_runs import runs, project

class MountainRuns(unittest.TestCase):
    def test_split(self):
        self.assertEqual(runs([.5,.8,np.nan,.6,0,.9,.9,0,.8],.5),
                         [(0,1,True,True),(3,3,True,False),(5,6,False,False),(8,8,False,True)])
    def test_empty(self):
        for x in [[],[np.nan],[0,.2]]:self.assertEqual(runs(x,.5),[])
    def test_tie(self):
        self.assertEqual(runs([0,.5,0],.5),[(1,1,False,False)])
    def test_no_extrapolation(self):
        z=np.array([2.,1.]);v=np.array([1.,0.])
        self.assertEqual(project(z,v,1.5),.5)
        for a in [0,3]:self.assertTrue(np.isnan(project(z,v,a)))
        self.assertTrue(np.isnan(project(z[::-1],v,1.5)))
