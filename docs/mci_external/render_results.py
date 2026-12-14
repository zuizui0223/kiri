"""Render the frozen external-site diagnostic without changing any model."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd


MODELS = ['raw_cf', 'train_prevalence', 'logistic_height', 'logistic_thermo', 'hgb_thermo']
LABELS = ['Raw ERA5 at site height', 'Training prevalence', 'Height / season logistic',
          'Thermodynamic logistic', 'Thermodynamic boosting']
CASES = [('reference_frozen_training', '#147d92', -.12, 'Original training (690 rows)'),
         ('exclude_alps_1995', '#c96336', .12, 'Exclude Alps 1995 (611 rows)')]


def render(root, out):
    root, out = Path(root), Path(out)
    summary = json.loads((root / 'evaluation/summary.json').read_text())
    metrics = pd.read_csv(root / 'evaluation/metrics.csv')
    primary = metrics.loc[metrics.period.eq('primary_2017') & metrics.target.eq('y')
                          & metrics.stratum.eq('all')].copy()
    if len(primary) != 10 or not primary.n_scored.gt(0).all():
        raise ValueError('No complete five-model primary-year comparison')
    if primary.n_scored.nunique() != 1 or primary.observed_frequency.nunique() != 1:
        raise ValueError('Primary model comparisons do not have common observed support')
    coverage = pd.read_csv(root / 'source_inputs/sample/sampling_by_year.csv')
    primary_coverage = coverage.loc[coverage.year.eq(2017)].iloc[0]
    n = int(primary.n_scored.iloc[0])
    positives = int(primary.n_positive.iloc[0])
    days = int(primary.n_utc_sampled_days.iloc[0])
    observed = float(primary.observed_frequency.iloc[0])
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, 3, figsize=(14.6, 5.1), sharey=True)
    specs = [('brier', 'Probability error: Brier', 'Lower is better'),
             ('roc_auc', 'Discrimination: ROC AUC', 'Higher is better'),
             ('predicted_frequency', 'Mean predicted frequency', 'Dashed line: observed on matched scans')]
    yy = np.arange(len(MODELS))
    for ax, (column, title, subtitle) in zip(axes, specs):
        for case, color, offset, label in CASES:
            values = primary.loc[primary.case.eq(case)].set_index('model').loc[MODELS, column]
            ax.scatter(values, yy + offset, color=color, marker='o' if offset < 0 else 's',
                       s=42, label=label, zorder=3)
        ax.set_title(title + '\n' + subtitle, fontsize=11, loc='left', pad=14)
        ax.set_yticks(yy, LABELS)
        ax.grid(axis='x', alpha=.22)
        if column == 'brier':
            ax.set_xlim(left=0)
        elif column == 'roc_auc':
            ax.axvline(.5, color='#8b939c', ls=':', lw=1)
            ax.set_xlim(0, 1)
        else:
            ax.axvline(observed, color='#323b44', ls='--', lw=1.4)
            ax.set_xlim(0, min(1., max(.3, float(primary.predicted_frequency.max()) * 1.13)))
            ax.xaxis.set_major_formatter(PercentFormatter(1))
    axes[0].invert_yaxis()
    fig.suptitle('Zeppelin, Svalbard: frozen-model transfer to a new site in 2017',
                 x=.02, y=.98, ha='left', fontsize=16, weight='bold')
    fig.text(.02, .895,
        f'{n} scored scans, {positives} cloud-positive, {days} nominal ERA5 UTC days. '
        f'Matched {int(primary_coverage.matched_scans)}/{int(primary_coverage.expected_slots)} fixed calendar slots.',
        fontsize=11, color='#404b56')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower left', bbox_to_anchor=(.015, .085), ncol=2, frameon=False)
    fig.text(.02, .055, 'Published visibility / inlet-state scans; missing calendar slots are not clear air.',
             color='#404b56', fontsize=10)
    fig.text(.02, .018, 'One Arctic site, selected observation support. No forest-canopy or global climatology validation.',
             color='#404b56', fontsize=10)
    fig.subplots_adjust(left=.19, right=.985, top=.76, bottom=.24, wspace=.28)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / 'zeppelin_primary_2017.png', dpi=220, facecolor='white')
    fig.savefig(out / 'zeppelin_primary_2017.svg', facecolor='white')
    plt.close(fig)
    svg = out / 'zeppelin_primary_2017.svg'
    svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines()) + '\n')
    primary.to_csv(out / 'primary_comparison.csv', index=False)
    evidence = {'status': summary['status'], 'n_scored': n, 'positives': positives,
                'sampled_nominal_utc_days': days, 'day_definition': 'UTC nominal ERA5 slot date',
                'observed_frequency_on_scans': observed,
                'calendar': primary_coverage.to_dict(), 'model_retrained_by_renderer': False,
                'release_ready': False}
    (out / 'figure_evidence.json').write_text(json.dumps(evidence, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    render(args.root, args.out)
