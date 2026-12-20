import unittest
import numpy as np
from kiri.support_components import third_block_witness,components
from kiri.environmental_support import block_distances,GROUPS
class Test(unittest.TestCase):
    def test_block_exclusion_and_exact_distance(self):
        a=np.array([[0.],[.1],[1.],[3.],[8.]])
        x=["a","a","b","c","d"];b=np.array([[0.],[0.]])
        y=["a","z"];d,i=third_block_witness(a,x,b,y)
        np.testing.assert_allclose(d,block_distances(a,x,b,y))
        np.testing.assert_allclose(abs(b[:,0]-a[i,0]),d)
        self.assertEqual(list(i),[4,3])
    def test_decomposition(self):
        n=2*sum(map(len,GROUPS.values()))
        a=np.zeros((1,n));b=np.arange(n,dtype=float)[None,:]
        q=components(a,b,[0])
        np.testing.assert_allclose(sum(q.values()),(b*b).sum(axis=1))
        self.assertEqual(len(q),2*len(GROUPS))
if __name__=="__main__":unittest.main()
