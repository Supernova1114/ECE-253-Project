"""Build a comparison grid PNG: original / C3HLM / USUIR (rows), one column per image.

Usage (from anywhere):
    python make_comparison_grid.py                      # images 1 2 3 4
    python make_comparison_grid.py --images 2 5 7 11    # pick the columns (any number)
    python make_comparison_grid.py --images haze_1 haze_2 haze_3 haze_4 BackscatteredFish_M --out new_grid.png
    python make_comparison_grid.py --cell 400           # taller cells / higher resolution
    python make_comparison_grid.py --images MICR0015 MICR0018 MICR0020 haze_1 haze_2 \
        --groups "Our Dataset:3" "SQUID Dataset:2"     # group headers spanning columns

Images are matched by file name without extension, searching each row's folder recursively (so
subfolders like custom_dataset/ and other_datasets/ work). For USUIR only J/ folders (enhanced images)
are searched. Each column's width follows its original image's aspect ratio.
"""
import argparse
import os

from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, 'dataset_images')

# (row label, root folder searched recursively, required parent folder name or None)
ROWS = [
    ('Original', os.path.join(DATA, 'original'), None),
    ('C3HLM\n2024\n(classical)', os.path.join(DATA, 'c3hlm_results'), None),   # Wang et al., IEEE TGRS 2024
    ('USUIR\n2022\n(learned)', os.path.join(DATA, 'usuir_results'), 'J'),     # Fu et al., AAAI 2022
]
EXTS = ('.png', '.bmp', '.jpg', '.jpeg', '.tif', '.tiff')


def find_image(root, stem, parent=None):
    """Return the path of <stem>.<any image ext> anywhere under root (optionally only in folders named parent)."""
    matches = []
    for dirpath, _, files in os.walk(root):
        if parent is not None and os.path.basename(dirpath) != parent:
            continue
        for f in files:
            name, ext = os.path.splitext(f)
            if name == stem and ext.lower() in EXTS:
                matches.append(os.path.join(dirpath, f))
    if not matches:
        raise FileNotFoundError(f'No image named {stem}.* under {root}')
    if len(matches) > 1:
        print(f'Warning: {stem} found {len(matches)} times under {root}; using {sorted(matches)[0]}')
    return sorted(matches)[0]


def load_font(size):
    for name in ('DejaVuSans-Bold.ttf', 'DejaVuSans.ttf', 'Arial.ttf'):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def fit(img, w, h):
    """Resize to fit inside a w x h box (keeps aspect ratio), centered on white."""
    img = img.convert('RGB')
    img.thumbnail((w, h), Image.LANCZOS)
    canvas = Image.new('RGB', (w, h), 'white')
    canvas.paste(img, ((w - img.width) // 2, (h - img.height) // 2))
    return canvas


def main():
    parser = argparse.ArgumentParser(description='Original vs C3HLM vs USUIR comparison grid')
    parser.add_argument('--images', nargs='+', default=['1', '2', '3', '4'],
                        help='image names (file names without extension), one per column')
    parser.add_argument('--out', default=os.path.join(DATA, 'comparison_grid.png'), help='output PNG path')
    parser.add_argument('--cell', type=int, default=300, help='height of each image cell in pixels')
    parser.add_argument('--groups', nargs='+', default=[],
                        help='group headers above the columns, as "Name:number_of_columns", left to right')
    opt = parser.parse_args()

    cell, pad = opt.cell, 10
    font = load_font(max(14, cell // 12))
    label_w = cell // 2 + 40   # left column for row labels
    header_h = cell // 8 + 10  # top row for column labels

    # Optional group headers spanning several columns, e.g. "Our Dataset:3"
    groups = []
    for g in opt.groups:
        name, _, n = g.rpartition(':')
        groups.append((name, int(n)))
    if groups and sum(n for _, n in groups) != len(opt.images):
        parser.error('--groups column counts must add up to the number of --images')
    group_h = header_h if groups else 0
    header_h += group_h

    # Column widths follow each original image's aspect ratio (row height = cell)
    col_w = []
    for stem in opt.images:
        with Image.open(find_image(ROWS[0][1], stem, ROWS[0][2])) as img:
            col_w.append(round(cell * img.width / img.height))
    col_x = [label_w + pad + sum(col_w[:c]) + c * pad for c in range(len(col_w))]

    width = col_x[-1] + col_w[-1] + pad
    height = header_h + len(ROWS) * (cell + pad) + pad
    grid = Image.new('RGB', (width, height), 'white')
    draw = ImageDraw.Draw(grid)

    # Group headers: name centered over its columns, with a line underneath
    c0 = 0
    for name, n in groups:
        x0, x1 = col_x[c0], col_x[c0 + n - 1] + col_w[c0 + n - 1]
        draw.text(((x0 + x1) // 2, group_h // 2), name, fill='black', font=font, anchor='mm')
        draw.line((x0 + 5, group_h - 4, x1 - 5, group_h - 4), fill='black', width=2)
        c0 += n

    # Column headers: "Image 3" for numbered images, otherwise the file name
    for c, stem in enumerate(opt.images):
        title = f'Image {stem}' if stem.isdigit() else stem
        draw.text((col_x[c] + col_w[c] // 2, group_h + (header_h - group_h) // 2), title,
                  fill='black', font=font, anchor='mm')

    for r, (label, folder, parent) in enumerate(ROWS):
        y = header_h + pad + r * (cell + pad)
        # Row label (method name, paper year, method type on separate lines)
        draw.multiline_text((label_w // 2, y + cell // 2), label,
                            fill='black', font=font, anchor='mm', align='center')
        for c, stem in enumerate(opt.images):
            with Image.open(find_image(folder, stem, parent)) as img:
                grid.paste(fit(img, col_w[c], cell), (col_x[c], y))

    os.makedirs(os.path.dirname(os.path.abspath(opt.out)), exist_ok=True)
    grid.save(opt.out)
    print('Saved', opt.out)


if __name__ == '__main__':
    main()
