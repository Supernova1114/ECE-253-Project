"""Build a 3x4 comparison grid PNG: original / C3HLM / USUIR (rows) for 4 images (columns).

Usage (from anywhere):
    python make_comparison_grid.py                      # images 1 2 3 4
    python make_comparison_grid.py --images 2 5 7 11    # pick the 4 columns
    python make_comparison_grid.py --out my_grid.png --cell 400
"""
import argparse
import os

from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, 'dataset_images')

ROWS = [
    ('Original', os.path.join(DATA, 'original')),
    ('C3HLM (classical)', os.path.join(DATA, 'c3hlm_results')),
    ('USUIR (learned)', os.path.join(DATA, 'usuir_results', 'uieb_model', 'J')),
]
EXTS = ('.png', '.bmp', '.jpg', '.jpeg', '.tif', '.tiff')


def find_image(folder, stem):
    """Return the path of <folder>/<stem>.<any image ext>."""
    for f in os.listdir(folder):
        name, ext = os.path.splitext(f)
        if name == stem and ext.lower() in EXTS:
            return os.path.join(folder, f)
    raise FileNotFoundError(f'No image named {stem}.* in {folder}')


def load_font(size):
    for name in ('DejaVuSans-Bold.ttf', 'DejaVuSans.ttf', 'Arial.ttf'):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def fit(img, cell):
    """Resize to fit inside a cell x cell box (keeps aspect ratio), centered on white."""
    img = img.convert('RGB')
    img.thumbnail((cell, cell), Image.LANCZOS)
    canvas = Image.new('RGB', (cell, cell), 'white')
    canvas.paste(img, ((cell - img.width) // 2, (cell - img.height) // 2))
    return canvas


def main():
    parser = argparse.ArgumentParser(description='Original vs C3HLM vs USUIR comparison grid')
    parser.add_argument('--images', nargs=4, default=['1', '2', '3', '4'],
                        help='4 image numbers (file names without extension), one per column')
    parser.add_argument('--out', default=os.path.join(DATA, 'comparison_grid.png'), help='output PNG path')
    parser.add_argument('--cell', type=int, default=300, help='size of each image cell in pixels')
    opt = parser.parse_args()

    cell, pad = opt.cell, 10
    font = load_font(max(14, cell // 12))
    label_w = cell // 2 + 40   # left column for row labels
    header_h = cell // 8 + 10  # top row for column labels

    cols = len(opt.images)
    width = label_w + cols * (cell + pad) + pad
    height = header_h + len(ROWS) * (cell + pad) + pad
    grid = Image.new('RGB', (width, height), 'white')
    draw = ImageDraw.Draw(grid)

    # Column headers
    for c, stem in enumerate(opt.images):
        x = label_w + pad + c * (cell + pad) + cell // 2
        draw.text((x, header_h // 2), f'Image {stem}', fill='black', font=font, anchor='mm')

    for r, (label, folder) in enumerate(ROWS):
        y = header_h + pad + r * (cell + pad)
        # Row label (wrapped onto two lines at the space before the parenthesis)
        draw.multiline_text((label_w // 2, y + cell // 2), label.replace(' (', '\n('),
                            fill='black', font=font, anchor='mm', align='center')
        for c, stem in enumerate(opt.images):
            x = label_w + pad + c * (cell + pad)
            with Image.open(find_image(folder, stem)) as img:
                grid.paste(fit(img, cell), (x, y))

    os.makedirs(os.path.dirname(os.path.abspath(opt.out)), exist_ok=True)
    grid.save(opt.out)
    print('Saved', opt.out)


if __name__ == '__main__':
    main()
