"""Dataset-level scores for the Opus 5.5 / Gemini 4 Neon / RF-DETR bottle predictions on the original images and
every enhancement method's images (C3HLM, USUIR, UIEC2-Net, Ancuti, Adaptive MSR, Modified Zero-DCE).

Writes a CSV, a markdown table, a small-multiples bar chart (precision, recall, F1, mean IoU), and one chart per
method pair (f1_iou_<set>_iou<x>.png: F1 and mean IoU per model, Original vs the two methods).
See box_metrics.py for the matching rule.

Usage:
    python tools/evaluate_llm_predictions.py                 # IoU threshold 0.5
    python tools/evaluate_llm_predictions.py --iou 0.3
"""
import argparse
import csv
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from box_metrics import match, read_boxes, summarize

# Data (dataset_images/) and results (llm_eval/) live in <repo>/artifact2_haze/
BASE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'artifact2_haze')
DATA = os.path.join(BASE, 'dataset_images')
GT_DIR = os.path.join(DATA, 'original', 'custom_bottle_dataset', 'annotations')
# (name, folder holding the prediction folders)
DATASETS = [
    ('Original', os.path.join('original', 'custom_bottle_dataset')),
    ('C3HLM', os.path.join('c3hlm_results', 'custom_bottle_dataset')),
    ('USUIR', os.path.join('usuir_results', 'custom_bottle_dataset')),
    ('UIEC2-Net', 'uiec2_results'),
    ('Ancuti', 'ancuti_results'),
    ('Adaptive MSR', 'adaptive_msr_results'),
    ('Mod. Zero-DCE', 'modified_zero_dce_results'),
]
MODELS = [('Opus 5.5', 'opus5.5_predictions', '#E8820C'), ('Gemini 4 Neon', 'gemini4_neon_predictions', '#3A9AD9'),
          ('RF-DETR', 'rf_detr_predictions', '#B02EB0')]
# Paper years, shown in chart labels only (tables/CSV keep the plain names)
YEARS = {'C3HLM': 2024, 'USUIR': 2022, 'UIEC2-Net': 2021, 'Ancuti': 2018, 'Adaptive MSR': 1997, 'Mod. Zero-DCE': 2020}


def disp(name):
    return f'{name} ({YEARS[name]})' if name in YEARS else name


# Method pairs (same as make_bottle_box_grid.py --set); each gets an F1 / IoU chart vs Original
METHOD_SETS = {'c3hlm_usuir': ['C3HLM', 'USUIR'], 'uiec2_ancuti': ['UIEC2-Net', 'Ancuti'],
               'msr_zerodce': ['Adaptive MSR', 'Mod. Zero-DCE']}
SET_COLORS = ['#9AA0A6', '#1F9E89', '#5B4FCF']  # Original = gray, then the two methods
METRICS = [('precision', 'Precision'), ('recall', 'Recall'), ('f1', 'F1-Score'), ('mean_iou', 'Mean IoU of matches')]


def evaluate(thresh):
    stems = sorted(os.path.splitext(f)[0] for f in os.listdir(GT_DIR) if f.endswith('.txt') and f != 'classes.txt')
    rows = []
    for ds_name, ds in DATASETS:
        for m_name, folder, _ in MODELS:
            tp = fp = fn = 0
            ious = []
            for s in stems:
                t, f, n, i = match(read_boxes(os.path.join(GT_DIR, s + '.txt')),
                                   read_boxes(os.path.join(DATA, ds, folder, s + '.txt')),
                                   thresh)
                tp, fp, fn, ious = tp + t, fp + f, fn + n, ious + i
            rows.append({'images': ds_name, 'model': m_name, **summarize(tp, fp, fn, ious)})
    return rows, len(stems)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--iou', type=float, default=0.5, help='IoU threshold for a match')
    parser.add_argument('--out', default=os.path.join(BASE, 'llm_eval'), help='output folder')
    opt = parser.parse_args()
    os.makedirs(opt.out, exist_ok=True)
    rows, n_img = evaluate(opt.iou)
    n_gt = rows[0]['tp'] + rows[0]['fn']
    tag = f'iou{opt.iou:g}'

    keys = list(rows[0])
    with open(os.path.join(opt.out, f'metrics_{tag}.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)
    lines = [f'IoU >= {opt.iou:g}, {n_img} images, {n_gt} ground-truth bottles\n',
             '| Images | Model | TP | FP | FN | Precision | Recall | F1 | Mean IoU |', '|' + '---|' * 9]
    for r in rows:
        lines.append(f"| {r['images']} | {r['model']} | {r['tp']} | {r['fp']} | {r['fn']} | {r['precision']:.3f} | "
                     f"{r['recall']:.3f} | {r['f1']:.3f} | {r['mean_iou']:.3f} |")
    table = '\n'.join(lines)
    with open(os.path.join(opt.out, f'metrics_{tag}.md'), 'w') as f:
        f.write(table + '\n')
    print(table)

    # Small multiples: one panel per metric, groups = image set, bars = model
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(len(METRICS), 1, figsize=(13, 3.2 * len(METRICS)), sharex=True)
    bw = 0.26
    for ax, (key, title) in zip(axes, METRICS):
        for k, (m_name, _, color) in enumerate(MODELS):
            vals = [next(r[key] for r in rows if r['images'] == d and r['model'] == m_name) for d, _ in DATASETS]
            xs = [i + (k - (len(MODELS) - 1) / 2) * (bw + 0.02) for i in range(len(DATASETS))]
            ax.bar(xs, vals, bw, color=color, label=m_name)
            for x, v in zip(xs, vals):
                ax.text(x, v + 0.015, f'{v:.2f}', ha='center', va='bottom', fontsize=7, color='#333333')
        ax.set_title(title, fontsize=11, loc='left')
        ax.set_ylabel('Score')
        ax.set_xticks(range(len(DATASETS)), [disp(d).replace(' (', '\n(') for d, _ in DATASETS])
        ax.set_ylim(0, 1.08)
        ax.grid(axis='y', color='#e5e5e5', linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
    fig.legend(*axes[0].get_legend_handles_labels(), loc='upper right', ncol=len(MODELS), frameon=False)
    fig.suptitle(f'Bottle detection vs ground truth (IoU ≥ {opt.iou:g}, {n_img} images, {n_gt} bottles)',
                 x=0.01, ha='left', fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    path = os.path.join(opt.out, f'metrics_{tag}.png')
    fig.savefig(path, dpi=150, bbox_inches='tight', pad_inches=0.15)
    print(f'\nSaved {path}')
    plt.close(fig)

    # One chart per method pair: F1 and mean IoU per model, Original vs the two methods
    for set_name, methods in METHOD_SETS.items():
        path = os.path.join(opt.out, f'f1_iou_{set_name}_{tag}.png')
        compare_chart(rows, ['Original'] + methods, opt.iou, n_img, n_gt, path)
        print(f'Saved {path}')


def compare_chart(rows, sets, iou_thresh, n_img, n_gt, path):
    """Grouped bars: x = model, bars = image set (Original first). Enhanced bars are labeled with their
    value and the change in points vs Original."""
    get = {(r['images'], r['model']): r for r in rows}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
    bw = 0.26
    for ax, (key, title) in zip(axes, [('f1', 'F1-Score'), ('mean_iou', 'Mean IoU of matches')]):
        for k, set_name in enumerate(sets):
            xs = [i + (k - (len(sets) - 1) / 2) * (bw + 0.02) for i in range(len(MODELS))]
            vals = [get[(set_name, m)][key] for m, _, _ in MODELS]
            ax.bar(xs, vals, bw, color=SET_COLORS[k], label=disp(set_name))
            for x, v, (m, _, _) in zip(xs, vals, MODELS):
                label = f'{v:.2f}'
                if k > 0:
                    d = v - get[('Original', m)][key]
                    label += f'\n{d:+.2f}' if abs(d) >= 0.005 else '\n\u00b10.00'
                ax.text(x, v + 0.015, label, ha='center', va='bottom', fontsize=8, color='#333333',
                        linespacing=1.1)
        ax.set_title(title, fontsize=11, loc='left')
        ax.set_xticks(range(len(MODELS)), [m for m, _, _ in MODELS])
        ax.set_ylim(0, 1.15)
        ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.grid(axis='y', color='#e5e5e5', linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
    axes[0].set_ylabel('Score')
    fig.suptitle(f'{" & ".join(disp(m) for m in sets[1:])} vs Original', x=0.01, y=0.995, ha='left', fontsize=12)
    fig.text(0.01, 0.925, f'IoU \u2265 {iou_thresh:g}, {n_img} images, {n_gt} bottles. '
             'Enhanced bars: value, then change vs Original.', ha='left', fontsize=9, color='#555555')
    fig.legend(*axes[0].get_legend_handles_labels(), loc='upper right', bbox_to_anchor=(0.995, 0.955),
               ncol=len(sets), frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(path, dpi=150, bbox_inches='tight', pad_inches=0.15)
    plt.close(fig)


if __name__ == '__main__':
    main()
