"""Plot recorded case-A arc rejection and accuracy probes; no capacity inference.

python3 verify/issue020_plot.py --output issues/evidence/020-case-A-diagnosis.png
Reads committed evidence only. Requires matplotlib in addition to numpy.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def plot(evidence, output):
    cause = json.loads((evidence/'020-case-A-arc-rejection-cause.json').read_text())
    probes = json.loads((evidence/'020-strict-force-prefixes.json').read_text())
    failures = [r for r in cause['failures'] if r['increment'] == 15 and 'requested_arc' in r]
    x = np.arange(len(failures))
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6), layout='constrained')
    a = axes[0]
    a.bar(x-.19, [r['requested_arc'] for r in failures], .38, label='Requested arc', color='#377eb8')
    a.bar(x+.19, [r['minimum_linearized_arc'] for r in failures], .38,
          label='Minimum for Newton line', color='#e07035')
    a.set(yscale='log', xticks=x, xticklabels=[f"Attempt {r['attempt']}" for r in failures],
          ylabel='Weighted displacement length (m)', title='Original increment 15: rejected arcs')
    a.legend(fontsize=8)
    a.text(.03, .04, 'Old accepted residual: 217,288 N\n'
           'At attempt 2, without its contribution:\nminimum arc = 0.0002005 m\n'
           '(force decomposition only)', transform=a.transAxes, fontsize=8,
           bbox=dict(facecolor='white', alpha=.9, edgecolor='.8'))
    datasets = [('A', 'Force ratio 1e-8; original arcs', '#e07035')]
    if 'A_half_arc' in probes:
        datasets.append(('A_half_arc', 'Force ratio 1e-8; half arcs', '#377eb8'))
    for key, label, color in datasets:
        report = probes[key]
        assert report['full_release_accepted'] is False
        h = np.array(report['accepted_history'])
        axes[1].plot(h[:, 2], h[:, 3], '.-', label=label, color=color, ms=3)
        axes[2].plot(h[:, 7], h[:, 3], '.-', label=label, color=color, ms=3)
        for a in axes[1:]:
            a.plot((h[-1, 2] if a is axes[1] else h[-1, 7]), h[-1, 3], 'x', color=color, ms=8)
    for a in axes[1:]:
        a.axhline(cause['accepted_centre_analysis']['accepted_factor'], ls='--', color='.4', lw=1,
                  label='Original last accepted factor')
        a.axhline(0, color='.8', lw=.8)
        a.set(ylabel='Release load factor λ')
        a.legend(fontsize=7, loc='best')
    axes[1].set(xlabel='Accumulated arc (m)', title='Accepted diagnostic trajectories')
    axes[2].set(xlabel='Monitored crown displacement uy (m)', title='Reversal depends on arc sequence')
    for a in axes:
        a.grid(alpha=.2)
        a.set_axisbelow(True)
    fig.suptitle('Issue 020 · case A · Numerical rejection identified; full release and physical capacity unresolved',
                 fontsize=12)
    fig.savefig(output, dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence', type=Path, default=Path(__file__).resolve().parents[1]/'issues/evidence')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    plot(args.evidence, args.output)
