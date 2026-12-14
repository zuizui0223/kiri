"""Describe covariate support in saved, geographically held-out MCI predictions.

This does not fit a model, change labels, remove reports or select a winner.
The current fixed protocol has complete month/daylight context; eligibility
below reproduces complete-case terrain inputs among the already core-eligible
rows saved in oof_predictions.csv. Row counts are checked against fold_metrics.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd


def audit(root):
    root = Path(root)
    p = pd.read_csv(root / 'oof_predictions.csv', dtype={'station_id': str}, low_memory=False)
    folds = pd.read_csv(root / 'fold_metrics.csv')
    cols = ['raw_cf', 'height_above_model_m', 'upslope_wind', 'wind_speed', 'terrain_slope']
    eligible = np.isfinite(p[cols].to_numpy(float)).all(axis=1)
    eligible &= p.wind_speed.ge(0) & p.terrain_slope.ge(0)
    rows, stations = [], []
    for region in sorted(p.region.unique()):
        train = p[eligible & p.region.ne(region)]
        test = p[eligible & p.region.eq(region)]
        fold = folds[(folds.region == region) & (folds.model == 'logistic_height_terrain_support')]
        if len(fold) != 1:
            raise ValueError('missing control fold')
        if len(train) != int(fold.iloc[0].n_train) or len(test) != int(fold.iloc[0].n_test_supported):
            raise ValueError('diagnostic eligibility differs from fitted fold support')
        lo, hi = train.height_above_model_m.min(), train.height_above_model_m.max()
        outside = ~test.height_above_model_m.between(lo, hi)
        rows.append({'held_out_region': region, 'train_rows': len(train),
                     'test_rows': len(test), 'train_stations': train.station_id.nunique(),
                     'train_height_min_m': lo, 'train_height_max_m': hi,
                     'test_rows_outside_height_range': int(outside.sum()),
                     'diagnostic_only': True})
        for sid, g in test.groupby('station_id'):
            stations.append({'held_out_region': region, 'station_id': sid,
                             'station_name': g.station_name.iloc[0] if 'station_name' in g else '',
                             'reports': len(g), 'positives': int(g.y.sum()),
                             'height_min_m': g.height_above_model_m.min(),
                             'height_max_m': g.height_above_model_m.max(),
                             'train_height_min_m': lo, 'train_height_max_m': hi,
                             'outside_height_range': bool((~g.height_above_model_m.between(lo, hi)).any()),
                             'observed_ascertainable_fraction': g.y.mean(),
                             'matched_height_mean_probability': g.p_logistic_height_terrain_support.mean(),
                             'terrain_mean_probability': g.p_logistic_terrain.mean()})
    pd.DataFrame(rows).to_csv(root / 'terrain_control_domain_by_region.csv', index=False)
    pd.DataFrame(stations).to_csv(root / 'terrain_control_domain_by_station.csv', index=False)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('calibration_directory')
    args = ap.parse_args()
    audit(args.calibration_directory)
