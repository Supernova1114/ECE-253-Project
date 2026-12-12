"""Table image: best vs other enhancement method per artifact, by F1 change vs Original for each detector.
Reads evaluation/llm_eval/metrics_iou<x>.csv (run evaluate_llm_predictions.py first).

Usage:
    python tools/make_best_method_table.py            # IoU 0.5 -> evaluation/llm_eval/best_method_per_artifact_iou0.5.png
    python tools/make_best_method_table.py --iou 0.3
"""
import argparse
import csv
import os

from PIL import Image, ImageDraw

from make_bottle_box_grid import load_font

# Data (detection_results/) and results (evaluation/llm_eval/) live in the repo root
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# (artifact, [(csv name, display name), ...]) - best method is chosen by the mean F1 change over the models
ARTIFACTS = [
    ('1. Color distortion', [('Ancuti', 'Ancuti (2018)'), ('UIEC2-Net', 'UIEC²-Net (2021)')]),
    ('2. Haze / backscatter', [('USUIR', 'USUIR (2022)'), ('C3HLM', 'C3HLM (2024)')]),
    ('3. Nonuniform lighting', [('Adaptive MSR', 'Adaptive MSR (1997)'), ('Mod. Zero-DCE', 'Mod. Zero-DCE (2020)')]),
]
MODELS = ['Opus 5.5', 'Gemini 4 Neon', 'RF-DETR']
GREEN, RED, GRAY = (0, 120, 50), (190, 30, 30), (110, 110, 110)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--iou', type=float, default=0.5)
    p.add_argument('--out', default=None)
    opt = p.parse_args()
    tag = f'iou{opt.iou:g}'
    with open(os.path.join(BASE, 'evaluation', 'llm_eval', f'metrics_{tag}.csv')) as f:
        f1 = {(r['images'], r['model']): float(r['f1']) for r in csv.DictReader(f)}
    delta = lambda m, d: f1[(m, d)] - f1[('Original', d)]

    S = 2  # render scale
    font, bold, head = load_font(17 * S, bold=False), load_font(17 * S), load_font(16 * S)
    title_f, note_f = load_font(21 * S), load_font(13 * S, bold=False)
    col_w = [250 * S, 250 * S, 130 * S, 150 * S, 130 * S, 120 * S]
    headers = ['Artifact', 'Method', 'Opus 5.5', 'Gemini 4 Neon', 'RF-DETR', 'Mean']
    row_h, head_h, top, pad = 46 * S, 52 * S, 84 * S, 24 * S
    W = sum(col_w) + 2 * pad
    H = top + head_h + 6 * row_h + 70 * S
    img = Image.new('RGB', (W, H), 'white')
    d = ImageDraw.Draw(img)
    d.text((pad, 22 * S), 'Best enhancement method per artifact', fill='black', font=title_f)
    d.text((pad, 54 * S), f'F1-Score change vs Original images (IoU ≥ {opt.iou:g}, 26 images, 92 bottles)',
           fill=GRAY, font=note_f)

    xs = [pad + sum(col_w[:i]) for i in range(len(col_w))]
    y = top
    d.rectangle((pad, y, W - pad, y + head_h), fill=(240, 240, 240))
    for i, h in enumerate(headers):
        anchor = 'lm' if i < 2 else 'mm'
        x = xs[i] + 12 * S if i < 2 else xs[i] + col_w[i] // 2
        d.text((x, y + head_h // 2), h, fill='black', font=head, anchor=anchor)
    y += head_h

    for a, (artifact, methods) in enumerate(ARTIFACTS):
        ranked = sorted(methods, key=lambda m: -sum(delta(m[0], md) for md in MODELS))
        if a:
            d.line((pad, y, W - pad, y), fill=(170, 170, 170), width=2 * S)
        d.text((xs[0] + 12 * S, y + row_h), artifact, fill='black', font=bold, anchor='lm')
        for k, (key, name) in enumerate(ranked):
            best = k == 0
            if best:
                d.rectangle((xs[1], y + 3 * S, W - pad, y + row_h - 3 * S), fill=(232, 245, 236))
            d.text((xs[1] + 12 * S, y + row_h // 2), ('★ ' if best else '   ') + name, fill='black',
                   font=bold if best else font, anchor='lm')
            vals = [delta(key, md) for md in MODELS]
            for i, v in enumerate(vals + [sum(vals) / len(vals)]):
                color = GRAY if abs(v) < 0.005 else (GREEN if v > 0 else RED)
                txt = '±0.00' if abs(v) < 0.005 else f'{v:+.2f}'
                d.text((xs[2 + i] + col_w[2 + i] // 2, y + row_h // 2), txt, fill=color,
                       font=bold if best else font, anchor='mm')
            y += row_h
    d.line((pad, y, W - pad, y), fill=(170, 170, 170), width=2 * S)
    d.text((pad, y + 16 * S), '★ = best of the pair (highest mean F1 change).  Green = better than Original, '
           'red = worse.  Changes under ~0.05 (2-3 boxes) may be noise.', fill=GRAY, font=note_f)

    out = opt.out or os.path.join(BASE, 'evaluation', 'llm_eval', f'best_method_per_artifact_{tag}.png')
    img.save(out)
    print(f'Saved {out} ({W}x{H})')


if __name__ == '__main__':
    main()
