"""Plain image grid (no labels, no boxes): the first N bottle images, or --images, tiled cols x rows.

Usage:
    python tools/make_image_grid.py                                 # 5 x 2 of the first 10 originals
    python tools/make_image_grid.py --images MICR0001 MICR0003 ... --cols 5 --rows 2 --tile 800 --gap 10
"""
import argparse
import os

from PIL import Image

# Data (dataset_images/) and results (llm_eval/) live in <repo>/artifact2_haze/
BASE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'artifact2_haze')
SRC = os.path.join(BASE, 'dataset_images', 'original', 'custom_bottle_dataset', 'images')
EXTS = ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')


def main():
    p = argparse.ArgumentParser(description='Plain image grid')
    p.add_argument('--src', default=SRC, help='image folder')
    p.add_argument('--images', nargs='+', default=None, help='image names without extension (default: first cols*rows)')
    p.add_argument('--cols', type=int, default=5)
    p.add_argument('--rows', type=int, default=2)
    p.add_argument('--tile', type=int, default=800, help='width of each image in pixels (height keeps aspect ratio)')
    p.add_argument('--gap', type=int, default=10, help='white space between images in pixels (0 = none)')
    p.add_argument('--out', default=os.path.join(BASE, 'dataset_images', 'original_bottle_grid.png'))
    opt = p.parse_args()

    files = {os.path.splitext(f)[0]: f for f in sorted(os.listdir(opt.src)) if f.lower().endswith(EXTS)}
    stems = opt.images or sorted(files)[:opt.cols * opt.rows]
    if len(stems) > opt.cols * opt.rows:
        p.error(f'{len(stems)} images do not fit in {opt.cols} x {opt.rows}')

    with Image.open(os.path.join(opt.src, files[stems[0]])) as im:
        th = round(opt.tile * im.height / im.width)
    tw, g = opt.tile, opt.gap
    grid = Image.new('RGB', (opt.cols * tw + (opt.cols - 1) * g, opt.rows * th + (opt.rows - 1) * g), 'white')
    for i, s in enumerate(stems):
        with Image.open(os.path.join(opt.src, files[s])) as im:
            tile = im.convert('RGB').resize((tw, th), Image.LANCZOS)
        grid.paste(tile, ((i % opt.cols) * (tw + g), (i // opt.cols) * (th + g)))
    grid.save(opt.out)
    print(f'Saved {opt.out} ({grid.width}x{grid.height}): {" ".join(stems)}')


if __name__ == '__main__':
    main()
