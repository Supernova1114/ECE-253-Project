"""Comparison grids of the bottle images with boxes drawn on them. Row 1 = Original, rows 2-3 = one --set:
    c3hlm_usuir   C3HLM / USUIR
    uiec2_ancuti  UIEC^2-Net / Ancuti fusion
    msr_zerodce   Adaptive MSR / Modified Zero-DCE

Each image gets four box sets (YOLO txt files, matched by file name):
    green      = ground truth  (original/custom_bottle_dataset/annotations/)
    orange     = Opus 5.5      (<row dataset>/opus5.5_predictions/)
    light blue = Gemini 4 Neon (<row dataset>/gemini4_neon_predictions/)
    magenta    = RF-DETR       (<row dataset>/rf_detr_predictions/)
Ground truth is the same for every row; predictions come from each row's own folder.
Boxes are drawn on the output grid only; the source images are never modified.
Under each image, one line per model: precision, recall, F1 against ground truth and mean IoU of the matches
(IoU >= 0.5 by default, --iou to change; see box_metrics.py). On the enhanced rows, the F1 is followed by its change in F1 points vs the
same model's F1 on the Original image: F1_enhanced - F1_original (e.g. 0.57 -> 0.86 shows +0.29), and the IoU
likewise. IoU is undefined ('-') when no box matched; its change then shows n/a.
Turn off with --no-stats.

Usage:
    python tools/make_bottle_box_grid.py                     # all three grids -> artifact2_haze/dataset_images/bottle_box_grid_<set>.png
    python tools/make_bottle_box_grid.py --iou 0.3           # same, looser matching -> ..._<set>_iou0.3.png
    python tools/make_bottle_box_grid.py --set uiec2_ancuti --images MICR0001 MICR0005 --out my_grid.png
    python tools/make_bottle_box_grid.py --cols 4 --cell 400
"""
import argparse
import os

from PIL import Image, ImageDraw, ImageFont

from box_metrics import IOU_THRESH, match, read_boxes, summarize

# Data (dataset_images/) and results (llm_eval/) live in <repo>/artifact2_haze/
BASE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'artifact2_haze')
DATA = os.path.join(BASE, 'dataset_images')
GT_DIR = os.path.join(DATA, 'original', 'custom_bottle_dataset', 'annotations')

# Row sets: (row label, dataset folder holding the prediction folders, image subfolder).
# Row 1 of every set is the original image; enhanced rows are compared against it.
ORIGINAL = ('Original', os.path.join(DATA, 'original', 'custom_bottle_dataset'), 'images')
SETS = {
    'c3hlm_usuir': [
        ORIGINAL,
        ('C3HLM\n2024\n(classical)', os.path.join(DATA, 'c3hlm_results', 'custom_bottle_dataset'), 'results'),
        ('USUIR\n2022\n(learned)', os.path.join(DATA, 'usuir_results', 'custom_bottle_dataset'), 'J'),
    ],
    'uiec2_ancuti': [
        ORIGINAL,
        ('UIEC\u00b2-Net\n2021\n(learned)', os.path.join(DATA, 'uiec2_results'), 'images'),
        ('Ancuti\nfusion 2018\n(classical)', os.path.join(DATA, 'ancuti_results'), 'images'),
    ],
    'msr_zerodce': [
        ORIGINAL,
        ('Adaptive\nMSR 1997\n(classical)', os.path.join(DATA, 'adaptive_msr_results'), 'images'),
        ('Modified\nZero-DCE\n2020\n(learned)', os.path.join(DATA, 'modified_zero_dce_results'), 'images'),
    ],
}
# (legend name, label folder or None for ground truth, color)
BOXES = [
    ('Ground truth', None, (0, 200, 0)),
    ('Opus 5.5', 'opus5.5_predictions', (255, 140, 0)),
    ('Gemini 4 Neon', 'gemini4_neon_predictions', (100, 200, 255)),
    ('RF-DETR', 'rf_detr_predictions', (220, 40, 220)),
]
EXTS = ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')


def find_image(folder, stem):
    for f in sorted(os.listdir(folder)):
        name, ext = os.path.splitext(f)
        if name == stem and ext.lower() in EXTS:
            return os.path.join(folder, f)
    raise FileNotFoundError(f'No image named {stem}.* in {folder}')


def load_font(size, bold=True):
    for name in (('DejaVuSans-Bold.ttf',) if bold else ()) + ('DejaVuSans.ttf', 'Arial.ttf'):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def render_cell(img_path, label_paths, w, h, line_w):
    """Downscaled copy of the image with every box set drawn on it (the file on disk is untouched)."""
    with Image.open(img_path) as src:
        img = src.convert('RGB').resize((w, h), Image.LANCZOS)
    draw = ImageDraw.Draw(img)
    for path, color in label_paths:
        for cx, cy, bw, bh in read_boxes(path):
            x0, y0 = (cx - bw / 2) * w, (cy - bh / 2) * h
            x1, y1 = (cx + bw / 2) * w, (cy + bh / 2) * h
            draw.rectangle((x0, y0, x1, y1), outline=color, width=line_w)
    return img


def fmt(value, denom):
    """Two-decimal score, or '-' when it is undefined (zero denominator)."""
    return f'{value:.2f}' if denom else '-'


def point_change(value, base):
    """' (+0.29)' style change in points vs the Original row, colored green/red by sign.
    value/base of None = undefined (e.g. IoU with no matched boxes): no change is shown, or ' (n/a)'."""
    if base is None and value is None:
        return '', 'black'
    if base is None or value is None:
        return ' (n/a)', 'gray'
    d = value - base
    if abs(d) < 0.005:
        return ' (\u00b10.00)', 'gray'
    return f' ({d:+.2f})', (0, 130, 50) if d > 0 else (200, 30, 30)


def main():
    parser = argparse.ArgumentParser(description='Bottle grid with ground-truth / Opus / Gemini / RF-DETR boxes')
    parser.add_argument('--images', nargs='+', default=None,
                        help='image names without extension (default: every image in the original images folder)')
    parser.add_argument('--cols', type=int, default=6, help='images per block; blocks are stacked vertically')
    parser.add_argument('--cell', type=int, default=300, help='height of each image cell in pixels')
    parser.add_argument('--iou', type=float, default=IOU_THRESH, help='IoU needed for a box to count as a match')
    parser.add_argument('--no-stats', action='store_true', help='hide the per-image P/R/F1/IoU lines')
    parser.add_argument('--set', choices=list(SETS) + ['all'], default='all',
                        help='which methods to show in rows 2-3 (default: all three grids)')
    parser.add_argument('--out', default=None,
                        help='output PNG path (single --set only; default dataset_images/bottle_box_grid_<set>[_iou<x>].png)')
    opt = parser.parse_args()
    names = list(SETS) if opt.set == 'all' else [opt.set]
    if opt.out and len(names) > 1:
        parser.error('--out needs a single --set')
    for name in names:
        suffix = '' if opt.iou == IOU_THRESH else f'_iou{opt.iou:g}'
        make_grid(opt, SETS[name], opt.out or os.path.join(DATA, f'bottle_box_grid_{name}{suffix}.png'))


def make_grid(opt, ROWS, out):
    stems = opt.images or sorted(os.path.splitext(f)[0] for f in os.listdir(os.path.join(ROWS[0][1], ROWS[0][2]))
                                 if f.lower().endswith(EXTS))
    cell, pad = opt.cell, 10
    font = load_font(max(14, cell // 12))
    line_w = max(2, cell // 100)
    label_w = cell // 2 + 40
    header_h = cell // 8 + 10
    legend_h = header_h

    # Cell width from the original image's aspect ratio
    widths = {}
    for s in stems:
        with Image.open(find_image(os.path.join(ROWS[0][1], ROWS[0][2]), s)) as img:
            widths[s] = round(cell * img.width / img.height)

    # Stats font: largest size (up to cell/19) at which the longest possible stats line fits the narrowest cell
    longest = max((n.split()[0] for n, _, _ in BOXES[1:]), key=len) + \
        '  P 0.00  R 0.00  F1 0.00 (+0.00)  IoU 0.00 (+0.00)'
    small_px = max(8, cell // 19)
    while small_px > 8:
        small = load_font(small_px, bold=False)
        if small_px + 6 + small.getlength(longest) <= min(widths.values()):
            break
        small_px -= 1
    small = load_font(small_px, bold=False)
    line_h = small_px + 6
    stats_h = 0 if opt.no_stats else line_h * (len(BOXES) - 1) + 6
    row_h = cell + stats_h + pad

    blocks = [stems[i:i + opt.cols] for i in range(0, len(stems), opt.cols)]
    block_h = header_h + len(ROWS) * row_h
    width = label_w + pad + max(sum(widths[s] + pad for s in b) for b in blocks)
    # make room for the legend (boxes + names + IoU note) when there are only a few columns
    measure = ImageDraw.Draw(Image.new('RGB', (1, 1)))
    legend_w = sum(legend_h // 2 + 8 + measure.textlength(n, font=font) + 40 for n, _, _ in BOXES)
    if not opt.no_stats:
        legend_w += measure.textlength(f'(match = IoU \u2265 {opt.iou:g})', font=font)
    width = max(width, round(label_w + pad + legend_w + pad))
    height = legend_h + len(blocks) * (block_h + pad) + pad
    grid = Image.new('RGB', (width, height), 'white')
    draw = ImageDraw.Draw(grid)

    # Legend
    x = label_w + pad
    for name, _, color in BOXES:
        sq = legend_h // 2
        y0 = (legend_h - sq) // 2
        draw.rectangle((x, y0, x + sq, y0 + sq), outline=color, width=line_w + 1)
        x += sq + 8
        draw.text((x, legend_h // 2), name, fill='black', font=font, anchor='lm')
        x += draw.textlength(name, font=font) + 40
    if not opt.no_stats:
        draw.text((x, legend_h // 2), f'(match = IoU \u2265 {opt.iou:g})', fill='black', font=font, anchor='lm')

    for b, block in enumerate(blocks):
        top = legend_h + b * (block_h + pad)
        col_x, cx = [], label_w + pad
        for s in block:
            col_x.append(cx)
            cx += widths[s] + pad
        for c, s in enumerate(block):
            draw.text((col_x[c] + widths[s] // 2, top + header_h // 2), s, fill='black', font=font, anchor='mm')
        base = {}  # (image, model) -> (F1, mean IoU or None) on the Original row
        for r, (label, ds, sub) in enumerate(ROWS):
            y = top + header_h + r * row_h
            draw.multiline_text((label_w // 2, y + cell // 2), label, fill='black', font=font,
                                anchor='mm', align='center')
            for c, s in enumerate(block):
                label_paths = [(os.path.join(folder and os.path.join(ds, folder) or GT_DIR, s + '.txt'), color)
                               for _, folder, color in BOXES]
                grid.paste(render_cell(find_image(os.path.join(ds, sub), s), label_paths,
                                       widths[s], cell, line_w), (col_x[c], y))
                if opt.no_stats:
                    continue
                gt = read_boxes(label_paths[0][0])
                for k, ((name, _, color), (path, _)) in enumerate(zip(BOXES[1:], label_paths[1:])):
                    m = summarize(*match(gt, read_boxes(path), opt.iou))
                    miou = m['mean_iou'] if m['tp'] else None
                    if r == 0:
                        base[(s, name)] = (m['f1'], miou)
                    b_f1, b_iou = base.get((s, name), (None, None))
                    ly = y + cell + 4 + k * line_h
                    tx = col_x[c] + line_h
                    draw.rectangle((col_x[c], ly + 2, col_x[c] + line_h - 6, ly + line_h - 4), fill=color)
                    # segments: (text, color); F1 / IoU changes vs the Original row are colored by sign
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
    print(f'Saved {out} ({width}x{height})')


if __name__ == '__main__':
    main()
