"""Reproduce the Phase C score figure from archived held-out metric tables.

No fitting or model selection occurs here. Run with the downloaded Actions
calibration directory as the positional argument and --out for the figure.
"""
from pathlib import Path
import argparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def draw(root, out):
    root, out = Path(root), Path(out)
    data = pd.read_csv(root / 'pairwise_fold_metrics.csv')
    comparisons = [
        ('raw_cf', 'logistic_cf_context', 'Cloud fraction calibration with season/daylight'),
        ('logistic_height_terrain_support', 'logistic_terrain', 'Adding wind and terrain: matched training support'),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11.7, 5.2), sharey=False)
    for ax, (a, b, title) in zip(axes, comparisons):
        part = data[(data.model_a == a) & (data.model_b == b)].sort_values('region')
        if part.empty:
            ax.text(.5, .5, 'No supported comparison', ha='center', transform=ax.transAxes)
            continue
        vals = part.brier_b_minus_a.to_numpy()
        y = np.arange(len(part))
        ax.barh(y, vals, color=np.where(vals < 0, '#2377a4', '#cb6548'), height=.62)
        ax.axvline(0, color='#444444', lw=1)
        ax.set_yticks(y, [f'{r.region}  (n={r.n_matched})' for r in part.itertuples()])
        ax.invert_yaxis()
        ax.set_xlabel('Brier(new) − Brier(reference)\nNegative values favor the new model')
        ax.set_title(title, fontsize=10, pad=12)
        ax.spines[['right', 'top']].set_visible(False)
        ax.grid(axis='x', alpha=.2)
        ax.set_axisbelow(True)
    fig.suptitle('Out-of-region fog-proxy evaluation', fontsize=15, y=.98)
    fig.text(.5, .02, 'Ascertainable sampled station reports only; not all-hour MCI frequency or 90 m accuracy.\nEach comparison uses identical test reports. Rows are not independent replicates; no IID confidence intervals are shown.',
             ha='center', va='bottom', fontsize=8, color='#444444')
    fig.tight_layout(rect=(0, .12, 1, .92))
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / 'regional_brier.png', dpi=180)
    fig.savefig(out / 'regional_brier.svg')
    plt.close(fig)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('calibration')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    draw(args.calibration, args.out)
