"""Dataset-level scores for Opus 5.5 / Gemini 4 Neon bottle predictions on Original / C3HLM / USUIR images.

Writes a CSV, a markdown table, and a small-multiples bar chart (precision, recall, F1, mean IoU).
See box_metrics.py for the matching rule.

Usage:
    python evaluate_llm_predictions.py                 # IoU threshold 0.5
    python evaluate_llm_predictions.py --iou 0.3
"""
import argparse
import csv
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from box_metrics import match, read_boxes, summarize

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, 'dataset_images')
GT_DIR = os.path.join(DATA, 'original', 'custom_bottle_dataset', 'annotations')
DATASETS = [('Original', 'original'), ('C3HLM', 'c3hlm_results'), ('USUIR', 'usuir_results')]
MODELS = [('Opus 5.5', 'opus5.5_predictions', '#E8820C'), ('Gemini 4 Neon', 'gemini4_neon_predictions', '#3A9AD9')]
METRICS = [('precision', 'Precision'), ('recall', 'Recall'), ('f1', 'F1'), ('mean_iou', 'Mean IoU of matches')]


def evaluate(thresh):
    stems = sorted(os.path.splitext(f)[0] for f in os.listdir(GT_DIR) if f.endswith('.txt') and f != 'classes.txt')
    rows = []
    for ds_name, ds in DATASETS:
        for m_name, folder, _ in MODELS:
            tp = fp = fn = 0
            ious = []
            for s in stems:
                t, f, n, i = match(read_boxes(os.path.join(GT_DIR, s + '.txt')),
                                   read_boxes(os.path.join(DATA, ds, 'custom_bottle_dataset', folder, s + '.txt')),
                                   thresh)
                tp, fp, fn, ious = tp + t, fp + f, fn + n, ious + i
            rows.append({'images': ds_name, 'model': m_name, **summarize(tp, fp, fn, ious)})
    return rows, len(stems)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--iou', type=float, default=0.5, help='IoU threshold for a match')
    parser.add_argument('--out', default=os.path.join(HERE, 'llm_eval'), help='output folder')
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
    fig, axes = plt.subplots(1, len(METRICS), figsize=(13, 3.6), sharey=True)
    bw = 0.36
    for ax, (key, title) in zip(axes, METRICS):
        for k, (m_name, _, color) in enumerate(MODELS):
            vals = [next(r[key] for r in rows if r['images'] == d and r['model'] == m_name) for d, _ in DATASETS]
            xs = [i + (k - 0.5) * (bw + 0.03) for i in range(len(DATASETS))]
            ax.bar(xs, vals, bw, color=color, label=m_name)
            for x, v in zip(xs, vals):
                ax.text(x, v + 0.015, f'{v:.2f}', ha='center', va='bottom', fontsize=8, color='#333333')
        ax.set_title(title, fontsize=11)
        ax.set_xticks(range(len(DATASETS)), [d for d, _ in DATASETS])
        ax.set_ylim(0, 1.08)
        ax.grid(axis='y', color='#e5e5e5', linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
    axes[0].set_ylabel('Score')
    fig.legend(*axes[0].get_legend_handles_labels(), loc='upper right', ncol=2, frameon=False)
    fig.suptitle(f'LLM bottle detection vs ground truth (IoU ≥ {opt.iou:g}, {n_img} images, {n_gt} bottles)',
                 x=0.01, ha='left', fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    path = os.path.join(opt.out, f'metrics_{tag}.png')
    fig.savefig(path, dpi=150)
    print(f'\nSaved {path}')


if __name__ == '__main__':
    main()
