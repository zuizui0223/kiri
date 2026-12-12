import unittest
import numpy as np
import pandas as pd
from kiri.inverse_sdm import synthetic,screen_po
from kiri.inverse_sdm_composition import screen_counts
C=["temperature","precipitation"]
class Composition(unittest.TestCase):
    def test_shared_effort(self):
        cells,_,_=synthetic(91)
        z=(cells.fog-cells.fog.mean())/cells.fog.std()
        rng=np.random.default_rng(123)
        e=np.exp(.9*z.to_numpy())
        parts=[]
        for sp,rate in [("null",2*e),("background",6*e),("positive",2*e*np.exp(.9*z.to_numpy()))]:
            n=rng.poisson(rate);keep=n>0
            parts.append(cells.loc[keep,["cell_id"]].assign(panel_id="p",species_id=sp,record_count=n[keep]))
        a=pd.concat(parts[:2],ignore_index=True)
        b=pd.concat([parts[1],parts[2]],ignore_index=True).assign(panel_id="q")
        r=screen_counts(pd.concat([a,b]),cells,C,"synthetic").set_index("species_id")
        self.assertLess(abs(r.loc["null","beta_discovery"]),.15)
        self.assertGreater(r.loc["positive","beta_discovery"],.35)
        self.assertEqual(r.loc["positive","direction"],"positive")
        self.assertFalse(r.multiplicity_confirmed.any())
    def test_po_confirmation_disabled_even_validated(self):
        cells,_,occ=synthetic()
        r=screen_po(occ,cells,C,"validated",independent_blocks=True)
        self.assertFalse(r.multiplicity_confirmed.any())
if __name__=="__main__":unittest.main()
