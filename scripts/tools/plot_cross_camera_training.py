import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

PROJECT = Path(__file__).resolve().parents[2]
COLORS = {'blue': '#0072B2', 'orange': '#D55E00', 'green': '#009E73', 'purple': '#CC79A7'}


def values(history, getter):
    return [getter(row) for row in history]


def save_curves(run):
    history = json.loads((run / 'history.json').read_text(encoding='utf-8'))
    if not history:
        raise ValueError('No completed epochs in history.json')
    epochs = values(history, lambda row: row['epoch'])
    style = {
        'font.family': 'DejaVu Sans', 'font.size': 9.5, 'axes.titlesize': 10.5,
        'axes.titleweight': 'semibold', 'axes.labelsize': 9.5, 'legend.fontsize': 8.5,
        'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5,
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.edgecolor': '#475569', 'axes.linewidth': 0.8,
        'grid.color': '#CBD5E1', 'grid.linewidth': 0.55, 'grid.alpha': 0.72,
        'lines.linewidth': 1.8, 'lines.markersize': 4.0,
        'pdf.fonttype': 42, 'svg.fonttype': 'none',
    }
    with plt.rc_context(style):
        figure, axes = plt.subplots(2, 2, figsize=(9, 7), layout='constrained')
        panels = [
            ('(a) Training loss', 'Loss',
             [('loss', 'Training loss', 'blue', '-', 'o')], None),
            ('(b) Pairwise win rate', 'Win rate',
             [('pairwise_win_rate', 'Pairwise win rate', 'green', '-', '^')], (0, 1)),
            ('(c) Top-K pixel coverage', 'Pixel coverage (%)',
             [('2', 'Top-2', 'orange', '--', 's'), ('4', 'Top-4', 'blue', '-', 'o'),
              ('6', 'Top-6', 'green', '-.', '^')], (0, 1)),
            ('(d) Learning rate', 'Learning rate',
             [('lr', 'Learning rate', 'purple', '-', 'D')], None),
        ]
        for axis, (title, ylabel, series, limits) in zip(axes.flat, panels):
            for key, label, color, linestyle, marker in series:
                if key in {'2', '4', '6'}:
                    y = [row['budgets'][key]['pixel_coverage'] for row in history]
                else:
                    y = values(history, lambda row, k=key: row.get(k) or 0)
                axis.plot(epochs, y, label=label, color=COLORS[color],
                          linestyle=linestyle, marker=marker, markersize=4,
                          markerfacecolor=COLORS[color], markeredgecolor='white',
                          markeredgewidth=0.6, linewidth=1.8,
                          markevery=max(1, len(history) // 20),
                          drawstyle='steps-post' if key == 'lr' else 'default')
            axis.set(title=title, xlabel='Epoch', ylabel=ylabel)
            if limits:
                axis.set_ylim(*limits)
            if key == 'lr':
                axis.set_yscale('log')
            axis.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
            axis.grid(axis='y', linestyle='--')
            axis.set_axisbelow(True)
            axis.legend(loc='best', frameon=False)
        directory = run / 'figures'
        directory.mkdir(exist_ok=True)
        paths = {}
        for extension in ('pdf', 'svg', 'png'):
            path = directory / f'training_curves.{extension}'
            temporary = path.with_suffix(f'.{extension}.tmp')
            figure.savefig(temporary, format=extension, dpi=300, facecolor='white')
            temporary.replace(path)
            paths[extension] = path
        plt.close(figure)
        return paths


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    args = parser.parse_args()
    run = (PROJECT / args.run).resolve()
    if not run.is_relative_to(PROJECT / 'outputs/runs') or not run.is_dir():
        parser.error('--run must be an existing directory inside outputs/runs')
    for path in save_curves(run).values():
        print(path)


if __name__ == '__main__':
    main()

