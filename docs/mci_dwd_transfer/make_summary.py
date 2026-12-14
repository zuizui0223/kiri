"""Summarize the frozen CI output without fitting or choosing a model."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluation', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    metrics = pd.read_csv(args.evaluation/'metrics.csv')
    pairs = pd.read_csv(args.evaluation/'paired_metrics.csv')
    primary = metrics.loc[metrics.case.eq('reference_frozen_training')
        & metrics.target.eq('y_low_visibility_qn3') & metrics.stratum.eq('all')].copy()
    if len(primary) != 10 or primary.n_scored.nunique() != 1:
        raise ValueError('primary metrics do not have the registered common candidate population')
    cols = ['training_endpoint', 'model', 'n_scored', 'n_positive', 'n_sampled_days',
            'brier', 'roc_auc', 'pr_auc', 'observed_frequency', 'predicted_frequency',
            'bias', 'station_month_diel_mae']
    primary[cols].to_csv(args.out/'primary_comparison.csv', index=False)
    paired = pairs.loc[pairs.target.eq('y_low_visibility_qn3') & pairs.stratum.eq('all')
        & pairs.comparison.eq('visibility_thermo_minus_fog_thermo')].copy()
    paired.to_csv(args.out/'primary_paired_comparison.csv', index=False)
    chosen = [('confirmed_fog', 'raw_cf', 'Raw ERA5 cloud fraction')]
    for endpoint, prefix in [('confirmed_fog', 'Fog-label'), ('measured_low_visibility', 'Visibility-label')]:
        for model, name in [('logistic_height', 'height'), ('logistic_thermo', 'thermodynamic'), ('hgb_thermo', 'boosting')]:
            chosen.append((endpoint, model, prefix+' / '+name))
    records = []
    for endpoint, model, label in chosen:
        row = primary.loc[primary.training_endpoint.eq(endpoint) & primary.model.eq(model)].iloc[0].to_dict()
        row['label'] = label
        row['color'] = '#67717D' if model == 'raw_cf' else ('#247B91' if endpoint == 'confirmed_fog' else '#B45F2C')
        records.append(row)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6), sharey=True, gridspec_kw={'width_ratios': [1, 1.1]})
    positions = list(range(len(records)))
    for ax, field, title in [(axes[0], 'brier', 'Probability error (lower is better)'),
                            (axes[1], 'predicted_frequency', 'Mean predicted probability')]:
        ax.barh(positions, [r[field] for r in records], color=[r['color'] for r in records], height=.62)
        ax.set_yticks(positions, [r['label'] for r in records])
        ax.set_title(title, fontsize=11, loc='left', pad=14)
        ax.grid(axis='x', color='#DDE2E5', linewidth=.6)
        ax.set_axisbelow(True)
        ax.spines[['top', 'right', 'left']].set_visible(False)
        ax.tick_params(axis='y', length=0, labelsize=9)
        maximum = max(r[field] for r in records)
        ax.set_xlim(0, max(maximum*1.23, .45 if field == 'predicted_frequency' else .2))
        for i, r in enumerate(records):
            text = f"{r[field]:.3f}" if field == 'brier' else f"{r[field]*100:.1f}%"
            ax.text(r[field]+ax.get_xlim()[1]*.018, i, text, va='center', fontsize=9)
    axes[0].invert_yaxis()
    axes[0].set_xlabel('Brier score')
    axes[1].set_xlabel('Probability among the same sampled hours')
    observed = primary.observed_frequency.iloc[0]
    axes[1].axvline(observed, color='#182A32', linestyle='--', linewidth=1.5)
    axes[1].text(observed, -.95, f'Observed {observed:.1%}', ha='center', fontsize=9)
    n, positive = int(primary.n_scored.iloc[0]), int(primary.n_positive.iloc[0])
    fig.suptitle(f'Brocken 2020: low visibility below 1 km\n{n} matched sampled hours; {positive} low-visibility observations',
                 fontsize=13, x=.04, ha='left', y=1.02)
    fig.text(.04, -.03, 'Training: archived 1995/2015 only. Source: DWD QN3, instrumental observations with dated height.\n'
             'Different observation endpoints; one site and sampled hours. This is not a validated canopy-immersion climatology.',
             fontsize=8, color='#45525A')
    fig.tight_layout()
    for extension in ('png', 'svg'):
        fig.savefig(args.out/('primary_diagnostic.'+extension), dpi=200, bbox_inches='tight')
    plt.close(fig)
    # Matplotlib's SVG serializer can emit whitespace-only lines; keep the
    # exported source clean without changing any plotted values.
    path = args.out/'primary_diagnostic.svg'
    path.write_text('\n'.join(line.rstrip() for line in path.read_text().splitlines())+'\n')
    paths = ['primary_comparison.csv', 'primary_paired_comparison.csv', 'primary_diagnostic.png', 'primary_diagnostic.svg']
    report = dict(primary_metrics=json.loads(primary[cols].to_json(orient='records')),
        primary_comparison=json.loads(paired.to_json(orient='records')), release_ready=False,
        source_sha256={name: hashlib.sha256((args.evaluation/name).read_bytes()).hexdigest()
                       for name in ('metrics.csv', 'paired_metrics.csv')},
        output_sha256={name: hashlib.sha256((args.out/name).read_bytes()).hexdigest() for name in paths})
    (args.out/'plot_manifest.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main()
