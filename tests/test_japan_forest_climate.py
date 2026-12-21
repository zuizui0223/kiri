import numpy as np
import pandas as pd
from scripts.japan_forest_climate import forest_smooth, score_pair

def test_smoothing_excludes_nonforest_and_missing():
    cloud = np.array([[1., .3, 1.], [.1, .5, .5], [1., .9, np.nan]])
    forest = np.array([[False, True, False], [True, True, True], [False, False, True]])
    smooth, support = forest_smooth(cloud, forest, radius=1)
    assert support[1,1] == 4
    assert np.isclose(smooth[1,1], .35)

def test_sparse_pairs_are_not_reported_as_negative_results():
    d = pd.DataFrame({"species":["pseudocamellia"]*3+["monadelpha"]*3,
                      "lat":[35.]*6, "lon":[136.]*6, "z":[500.]*6,
                      "bio1":[10.]*6,"bio6":[-2.]*6,"bio12":[1500.]*6,
                      "bio19":[300.]*6,"snow":[.01]*6,"coarse":[.6]*6,"forest_rank":[.7]*6})
    assert score_pair(d,"pseudocamellia","monadelpha",50)["status"] == "insufficient_support"
