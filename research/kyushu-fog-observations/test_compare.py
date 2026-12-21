import unittest
import pandas as pd
from compare_fog import region_folds,prepare_labels,split_metrics

class Guard(unittest.TestCase):
    def test_joint_holdout(self):
        d=pd.DataFrame({'region':['a','a','b','b'], 'period':[2023,2024,2023,2024]})
        for r,y,tr,te in region_folds(d):
            self.assertFalse(((d.loc[tr,'region']==r)|(d.loc[tr,'period']==y)).any())
            self.assertTrue(((d.loc[te,'region']==r)&(d.loc[te,'period']==y)).all())
    def test_ambiguous_low_vis_not_negative(self):
        y=prepare_labels(pd.Series(['fog','fog_with_precipitation','non_fog_visibility','low_visibility_with_precipitation','unknown_visibility']))
        self.assertEqual(y.iloc[:3].tolist(),[1,1,0])
        self.assertTrue(y.iloc[3:].isna().all())
    def test_frequency_error_equal_site_weight(self):
        d=pd.DataFrame(dict(site=['a','a','b'],y=[1,1,0],prob=[.8,.8,.7]))
        m=split_metrics(d)
        self.assertAlmostEqual(m['site_frequency_mae_pp'],45)
        self.assertEqual(m['positives'],2)

if __name__=='__main__':unittest.main()
