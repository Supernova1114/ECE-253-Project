"""Slide-sized version of make_bottle_box_grid.py: one 16:9 image per method pair (Google Slides' default page),
with only as many image columns as fit on it.

Rows, boxes and per-image stats are the same as make_bottle_box_grid.py (Original + two enhanced rows; green = ground
truth, orange = Opus 5.5, light blue = Gemini 4 Neon, magenta = RF-DETR). Columns are chosen per method pair:
    left        the image whose scores dropped the most with enhancement   ("Worst decrease")
    middle      images picked at random from the rest (--seed), shown in score order   ("Random sample")
    right       the image whose scores rose the most                          ("Best increase")

Per-image score (shown under each image name): for every model (Opus, Gemini, RF-DETR) and both enhanced rows, the
change vs the Original row in F1 and in mean IoU (IoU ≥ --iou matching, see box_metrics.py). ΔF1 and ΔIoU are the
averages of those changes (ΔIoU only over cases where IoU is defined on both rows, i.e. some box matched).
Ranking uses --rank: f1+iou (default, ΔF1 + ΔIoU), f1, or iou.

Usage:
    python tools/make_bottle_box_slide.py                       # all three -> artifact2_haze/dataset_images/bottle_box_slide_<set>.png
    python tools/make_bottle_box_slide.py --set uiec2_ancuti --seed 3
    python tools/make_bottle_box_slide.py --iou 0.3 --rank f1
    python tools/make_bottle_box_slide.py --cell 500            # higher resolution (same layout)
"""
import argparse
import os
import random

from PIL import Image, ImageDraw

from box_metrics import IOU_THRESH, match, read_boxes, summarize
from make_bottle_box_grid import (BOXES, DATA, EXTS, GT_DIR, SETS, find_image, fmt, load_font, point_change,
                                  render_cell)

SLIDE_ASPECT = 16 / 9   # Google Slides default page (10 in x 5.625 in)
GROUPS = [('Worst decrease', (190, 30, 30)), ('Random sample', (90, 90, 90)), ('Best increase', (0, 130, 50))]


def label_paths(ds, stem):
    return [(os.path.join(os.path.join(ds, folder) if folder else GT_DIR, stem + '.txt'), color)
            for _, folder, color in BOXES]


def image_scores(rows, stems, iou):
    """stem -> (mean ΔF1, mean ΔIoU) over models x enhanced rows, vs the Original row."""
    scores = {}
    for s in stems:
        gt = read_boxes(os.path.join(GT_DIR, s + '.txt'))
        per_row = []
        for _, ds, _ in rows:
            ms = []
            for path, _ in label_paths(ds, s)[1:]:
                m = summarize(*match(gt, read_boxes(path), iou))
                ms.append((m['f1'], m['mean_iou'] if m['tp'] else None))
            per_row.append(ms)
        d_f1, d_iou = [], []
        for enh in per_row[1:]:
            for (f1, mi), (f1_0, mi_0) in zip(enh, per_row[0]):
                d_f1.append(f1 - f1_0)
                if mi is not None and mi_0 is not None:
                    d_iou.append(mi - mi_0)
        scores[s] = (sum(d_f1) / len(d_f1), sum(d_iou) / len(d_iou) if d_iou else 0.0)
    return scores


def rank_value(score, rank):
    d_f1, d_iou = score
    return {'f1': d_f1, 'iou': d_iou, 'f1+iou': d_f1 + d_iou}[rank]


def make_slide(opt, rows, out):
    first_ds, first_sub = rows[0][1], rows[0][2]
    stems = sorted(os.path.splitext(f)[0] for f in os.listdir(os.path.join(first_ds, first_sub))
                   if f.lower().endswith(EXTS))
    scores = image_scores(rows, stems, opt.iou)
    order = sorted(stems, key=lambda s: (rank_value(scores[s], opt.rank), s))

    cell, pad = opt.cell, 10
    font = load_font(max(14, cell // 12))
    sub_font = load_font(max(11, cell // 17), bold=False)
    line_w = max(2, cell // 100)
    label_w = cell // 2 + 40
    legend_h = cell // 8 + 10
    group_h = cell // 8 + 10
    header_h = cell // 8 + 10 + max(11, cell // 17) + 6   # image name + score line
    with Image.open(find_image(os.path.join(first_ds, first_sub), stems[0])) as img:
        cw = round(cell * img.width / img.height)

    # Stats font: largest size at which the longest stats line fits the cell width
    longest = max((n.split()[0] for n, _, _ in BOXES[1:]), key=len) + \
        '  P 0.00  R 0.00  F1 0.00 (+0.00)  IoU 0.00 (+0.00)'
    small_px = max(8, cell // 19)
    while small_px > 8 and small_px + 6 + load_font(small_px, bold=False).getlength(longest) > cw:
        small_px -= 1
    small = load_font(small_px, bold=False)
    line_h = small_px + 6
    stats_h = line_h * (len(BOXES) - 1) + 6
    row_h = cell + stats_h + pad
    height = legend_h + group_h + header_h + len(rows) * row_h + pad

    # Columns: as many as fit in a 16:9 page at this height (at least worst + 1 random + best)
    n_cols = max(3, int((height * SLIDE_ASPECT - label_w - pad) // (cw + pad)))
    n_cols = min(n_cols, len(stems))
    worst, best = order[0], order[-1]
    middle = random.Random(opt.seed).sample(order[1:-1], n_cols - 2)
    cols = [worst] + sorted(middle, key=order.index) + [best]

    grid_w = label_w + pad + n_cols * (cw + pad)
    width = max(grid_w, round(height * SLIDE_ASPECT))
    x0 = (width - grid_w) // 2          # center the grid on the 16:9 page
    grid = Image.new('RGB', (width, height), 'white')
    draw = ImageDraw.Draw(grid)

    # Legend
    x = x0 + label_w + pad
    for name, _, color in BOXES:
        sq = legend_h // 2
        draw.rectangle((x, (legend_h - sq) // 2, x + sq, (legend_h + sq) // 2), outline=color, width=line_w + 1)
        x += sq + 8
        draw.text((x, legend_h // 2), name, fill='black', font=font, anchor='lm')
        x += draw.textlength(name, font=font) + 30
    draw.text((x, legend_h // 2), f'(match = IoU ≥ {opt.iou:g})', fill='black', font=font, anchor='lm')

    col_x = [x0 + label_w + pad + c * (cw + pad) for c in range(n_cols)]

    # Column-range labels with a bracket line: worst | random sample | best
    spans = [(0, 0), (1, n_cols - 2), (n_cols - 1, n_cols - 1)]
    gy = legend_h
    for (name, color), (c0, c1) in zip(GROUPS, spans):
        if c1 < c0:
            continue
        xa, xb = col_x[c0], col_x[c1] + cw
        draw.text(((xa + xb) // 2, gy + group_h // 2 - 2), name, fill=color, font=font, anchor='mm')
        draw.line((xa + 4, gy + group_h - 3, xb - 4, gy + group_h - 3), fill=color, width=3)

    # Column headers: image name + its score
    hy = legend_h + group_h
    for c, s in enumerate(cols):
        d_f1, d_iou = scores[s]
        draw.text((col_x[c] + cw // 2, hy + 4), s, fill='black', font=font, anchor='mt')
        draw.text((col_x[c] + cw // 2, hy + header_h - 4),
                  f'avg ΔF1 {d_f1:+.2f}   avg ΔIoU {d_iou:+.2f}', fill='black', font=sub_font, anchor='mb')

    top = legend_h + group_h + header_h
    base = {}
    for r, (label, ds, sub) in enumerate(rows):
        y = top + r * row_h
        draw.multiline_text((x0 + label_w // 2, y + cell // 2), label, fill='black', font=font,
                            anchor='mm', align='center')
        for c, s in enumerate(cols):
            paths = label_paths(ds, s)
            grid.paste(render_cell(find_image(os.path.join(ds, sub), s), paths, cw, cell, line_w), (col_x[c], y))
            gt = read_boxes(paths[0][0])
            for k, ((name, _, color), (path, _)) in enumerate(zip(BOXES[1:], paths[1:])):
                m = summarize(*match(gt, read_boxes(path), opt.iou))
                miou = m['mean_iou'] if m['tp'] else None
                if r == 0:
                    base[(s, name)] = (m['f1'], miou)
                b_f1, b_iou = base[(s, name)]
                ly = y + cell + 4 + k * line_h
                tx = col_x[c] + line_h
                draw.rectangle((col_x[c], ly + 2, col_x[c] + line_h - 6, ly + line_h - 4), fill=color)
                segs = [(f"{name.split()[0]}  P {fmt(m['precision'], m['tp'] + m['fp'])}  "
                         f"R {fmt(m['recall'], m['tp'] + m['fn'])}  F1 {m['f1']:.2f}", 'black')]
                if r > 0:
                    segs.append(point_change(m['f1'], b_f1))
                segs.append((f"  IoU {fmt(m['mean_iou'], m['tp'])}", 'black'))
                if r > 0:
                    segs.append(point_change(miou, b_iou))
                for text, fill in segs:
                    draw.text((tx, ly), text, fill=fill, font=small)
                    tx += draw.textlength(text, font=small)

    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    grid.save(out)
    print(f'Saved {out} ({width}x{height}, {n_cols} columns: worst {worst}, best {best})')


def main():
    parser = argparse.ArgumentParser(description='16:9 slide grid: worst / random / best images per method pair')
    parser.add_argument('--set', choices=list(SETS) + ['all'], default='all', help='method pair (default: all three)')
    parser.add_argument('--iou', type=float, default=IOU_THRESH, help='IoU needed for a box to count as a match')
    parser.add_argument('--rank', choices=['f1+iou', 'f1', 'iou'], default='f1+iou',
                        help='how worst/best are chosen: avg ΔF1 + avg ΔIoU (default), or just one of them')
    parser.add_argument('--seed', type=int, default=0, help='random seed for the middle columns')
    parser.add_argument('--cell', type=int, default=300, help='height of each image cell in pixels')
    parser.add_argument('--out', default=None, help='output PNG path (single --set only)')
    opt = parser.parse_args()
    names = list(SETS) if opt.set == 'all' else [opt.set]
    if opt.out and len(names) > 1:
        parser.error('--out needs a single --set')
    for name in names:
        suffix = '' if opt.iou == IOU_THRESH else f'_iou{opt.iou:g}'
        make_slide(opt, SETS[name], opt.out or os.path.join(DATA, f'bottle_box_slide_{name}{suffix}.png'))


if __name__ == '__main__':
    main()
