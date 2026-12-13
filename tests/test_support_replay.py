import unittest
from kiri.support_replay import check_scaler
class SupportReplayTest(unittest.TestCase):
    def test_roundoff(self):
        a={"x":{"group":"surface","n_finite":100,"scale":0.100000000000001}}
        b={"x":{"group":"surface","n_finite":100,"scale":.1}}
        self.assertEqual(check_scaler(a,b)["roundoff_fields"],1)
    def test_material(self):
        with self.assertRaises(ValueError):check_scaler({"x":{"scale":.11}},{"x":{"scale":.1}})
        with self.assertRaises(ValueError):check_scaler({"x":{"n_finite":100}},{"x":{"n_finite":101}})
        with self.assertRaises(ValueError):check_scaler({"x":{"scale":.1}},{"y":{"scale":.1}})
if __name__=="__main__":unittest.main()
