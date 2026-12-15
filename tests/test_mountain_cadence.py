import unittest
from itertools import product
import numpy as np
from scripts.mountain_cadence import features,thin

class TestCadence(unittest.TestCase):
    def test_all_sequences(self):
        x=np.array(list(product([False,True],repeat=12))).T
        f=features(x)
        for step in [3,6]:
            d,_=thin(x,step,f)
            for j,v in enumerate(x.T):
                seq=''.join('1' if b else '0' for b in v)
                self.assertEqual(f['gap'][j],max(map(len,seq.split('1'))))
                inside=max(map(len,seq.strip('0').split('1')),default=0)
                self.assertEqual(np.nan_to_num(f['inside_gap'][j]),inside)
                counts=np.zeros(4)
                starts=[k+1 for k in range(len(seq)-1) if seq[k:k+2]=='01']
                for phase in range(step):
                    samples=list(range(phase,len(seq),step))
                    for k in starts:
                        end=seq.find('0',k)
                        pos=next((i for i,t in enumerate(samples) if k<=t<(len(seq) if end<0 else end)),None)
                        if pos is None:counts[0]+=1
                        elif pos==0:counts[1]+=1
                        elif v[samples[pos-1]]:counts[2]+=1
                        else:counts[3]+=1
                for key,n in zip(['missed','left','merged','detected'],counts):
                    self.assertAlmostEqual(d[key][j],n/step)
