"""Export static figures for the fixed development/test and planning results."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--neural', type=Path, required=True)
    parser.add_argument('--system', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    neural = json.loads((args.neural / 'metrics.json').read_text())
    system = json.loads((args.system / 'metrics.json').read_text())
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    names = ['B11', 'B18-auto-adds', 'B18-tapped', 'B18-auto']
    labels = ['B11', 'B18 + simulated adds', 'B18 + correct list', 'B18 automatic (menu65)']
    historical_dev = [.2778, .2555, .2365, .5153]
    test = [neural['aggregate'][n]['normalized_nutrient_mae_mean'] for n in names]
    sd = [neural['aggregate'][n]['normalized_nutrient_mae_seed_sd'] for n in names]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    x = np.arange(len(names))
    a = ax.bar(x-.19, historical_dev, .38, label='Historical dev: 538 dishes', color='#a8b9b0')
    b = ax.bar(x+.19, test, .38, yerr=sd, capsize=3, label='Fixed-checkpoint test: 506 dishes', color='#185b48')
    ax.bar_label(a, fmt='%.4f', fontsize=8, padding=3)
    ax.bar_label(b, fmt='%.4f', fontsize=8, padding=3)
    ax.set_xticks(x, labels, rotation=12, ha='right')
    ax.set_ylabel('Normalized nutrient MAE (lower is better)')
    ax.set_title('Development references and reserved-test evaluation')
    ax.legend(frameon=False)
    fig.text(.02, .01, 'Means of separate seed metrics; test error bars are seed SD. Assisted lists use annotations, not real users.', fontsize=8)
    fig.tight_layout(rect=[0, .06, 1, 1])
    fig.savefig(args.output / 'neural_dev_test.png', dpi=180)
    plt.close(fig)
    lookup = {(r['model'], r['policy']): r for r in system['aggregate']}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for offset, model, color in [(-.18, 'B11', '#a8b9b0'), (.18, 'B18-auto-adds', '#185b48')]:
        values = [lookup[(model, policy)] for policy in ['joint', 'protein_only']]
        bars = axes[0].bar(np.arange(2)+offset, [v['true_joint_score_mean'] for v in values], .36,
                           yerr=[v['true_joint_score_mean_seed_sd'] for v in values], capsize=3, label=model, color=color)
        axes[0].bar_label(bars, fmt='%.4f', fontsize=8, padding=3)
        bars = axes[1].bar(np.arange(2)+offset, [100*v['true_ceiling_violation_mean'] for v in values], .36, label=model, color=color)
        axes[1].bar_label(bars, fmt='%.2f%%', fontsize=8, padding=3)
    for ax in axes:
        ax.set_xticks([0, 1], ['Joint ranking', 'Protein-only ranking'])
    axes[0].set_ylabel('True final target deviation (lower is better)')
    axes[1].set_ylabel('True daily ceiling violations (%)')
    axes[0].legend(frameon=False)
    fig.suptitle('Held-out C/D replay: one fixed profile and Gordon dinner snapshot')
    fig.text(.02, .01, 'Outcomes use true consumed dish labels. The joint planner optimizes the joint objective; user utility is not measured.', fontsize=8)
    fig.tight_layout(rect=[0, .06, 1, .96])
    fig.savefig(args.output / 'heldout_system_outcomes.png', dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    main()
