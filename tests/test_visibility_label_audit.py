import unittest
import numpy as np
from kiri.visibility_label_audit import labels
class Test(unittest.TestCase):
    def test_unknown(self):
        self.assertEqual(labels(10000,"","")["historical"],0)
        self.assertTrue(np.isnan(labels(10000,"","")["explicit_negative"]))
    def test_patch(self):
        a=labels(600,"","31")
        self.assertTrue(np.isnan(a["historical"]))
        self.assertEqual(a["patch_inclusive"],1)
        self.assertEqual(labels(2000,"41","")["current_code_only"],1)
    def test_recent(self):
        a=labels(10000,"28","")
        self.assertTrue(np.isnan(a["historical"]))
        self.assertTrue(np.isnan(a["current_code_only"]))
    def test_visibility(self):
        a=labels(600,"42","")
        self.assertEqual(a["historical"],1)
        self.assertTrue(np.isnan(labels(1500,"42","")["historical"]))
        self.assertTrue(np.isnan(labels(2000,"00","")["strong_contrast"]))
if __name__=="__main__":unittest.main()
