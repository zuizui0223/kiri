import unittest
import numpy as np
from kiri.inverse_sdm import synthetic,screen_pa,screen_po,iter_po_panels,validate_cells

C=["temperature","precipitation"]
class InverseSDM(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cells,cls.pa,cls.occ=synthetic()
    def test_direction_and_null(self):
        r=screen_pa(self.pa,C,"synthetic").set_index("species_id")
        self.assertEqual(r.loc["positive","direction"],"positive")
        self.assertEqual(r.loc["negative","direction"],"negative")
        for n in ["positive","negative"]:
            self.assertTrue(r.loc[n,"replicated_directional_candidate"])
            self.assertGreater(r.loc[n,"mean_delta_auc"],.05)
        self.assertLess(abs(r.loc["null","mean_delta_auc"]),.02)
        self.assertFalse(r.multiplicity_confirmed.any())
        self.assertTrue(r.q_by.isna().all())
    def test_po_relative_recording(self):
        panels=list(iter_po_panels(self.occ,self.cells,C))
        self.assertTrue(all(p["mode"].eq("PO").all() for p in panels))
        self.assertTrue(all(len(p)==len(self.cells) for p in panels))
        r=screen_po(self.occ,self.cells,C,"synthetic").set_index("species_id")
        self.assertEqual(r.loc["positive","direction"],"positive")
        self.assertEqual(r.loc["negative","direction"],"negative")
        self.assertEqual(r.loc["background","status"],"blocked")
    def test_confounded_fog(self):
        d=self.pa.assign(fog=self.pa.temperature-self.pa.temperature.min())
        r=screen_pa(d,C,"proxy")
        self.assertTrue(r.status.eq("blocked").all())
        self.assertTrue(r.reason.eq("fog_not_separable_from_baseline_and_block").all())
    def test_split_leakage(self):
        d=self.cells.copy();d.loc[d.index[0],"split"]="validation"
        with self.assertRaisesRegex(ValueError,"leakage"):
            validate_cells(d,C)
    def test_coverage_and_duplicate(self):
        d=self.pa.assign(coverage=.1)
        r=screen_pa(d,C,"proxy")
        self.assertTrue(r.status.eq("blocked").all())
        d=self.pa.iloc[[0,0]].copy()
        with self.assertRaisesRegex(ValueError,"duplicate"):
            screen_pa(d,C,"proxy")
    def test_no_promotion_of_proxy(self):
        r=screen_pa(self.pa,C,"proxy",independent_blocks=True)
        self.assertFalse(r.multiplicity_confirmed.any())
        self.assertTrue(r.loc[r.status.eq("tested"),"q_by"].notna().all())

if __name__=="__main__":unittest.main()
