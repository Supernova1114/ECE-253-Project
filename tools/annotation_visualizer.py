"""Preview YOLO bounding-box annotations on a folder of images.

Keys:  Right / Left arrow (or d / a)  next / previous image
       Home / End                      first / last image
       q or Esc                        quit

Usage (from the repo root):
    python tools/annotation_visualizer.py                     # original bottle images
    python tools/annotation_visualizer.py --images artifact2_haze/dataset_images/c3hlm_results/custom_bottle_dataset/results
    python tools/annotation_visualizer.py --images artifact2_haze/dataset_images/usuir_results/custom_bottle_dataset/J

Labels are YOLO txt files (class x_center y_center width height, normalized 0-1) matched to images by
file name without extension, so the same labels work for the original and the dehazed versions.
"""
import argparse
import os
import tkinter as tk

from PIL import Image, ImageDraw, ImageFont, ImageTk

# Data (dataset_images/) and results (llm_eval/) live in <repo>/artifact2_haze/
BASE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'artifact2_haze')
BOTTLE = os.path.join(BASE, 'dataset_images', 'original', 'custom_bottle_dataset')
EXTS = ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')
COLORS = ['#ff3030', '#30c0ff', '#40ff40', '#ffd030', '#ff40ff', '#ff8020']


def load_font(size):
    for name in ('DejaVuSans-Bold.ttf', 'DejaVuSans.ttf', 'Arial.ttf'):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def read_labels(path):
    """Return [(class_id, xc, yc, w, h), ...] from a YOLO txt file ([] if missing)."""
    boxes = []
    if os.path.isfile(path):
        for line in open(path):
            parts = line.split()
            if len(parts) >= 5:
                boxes.append((int(float(parts[0])), *map(float, parts[1:5])))
    return boxes


class Viewer:
    def __init__(self, root, image_paths, label_dir, class_names):
        self.root, self.paths, self.label_dir, self.names = root, image_paths, label_dir, class_names
        self.i = 0
        # Fit images to ~90% of the screen
        self.max_w = int(root.winfo_screenwidth() * 0.9)
        self.max_h = int(root.winfo_screenheight() * 0.85)
        self.label = tk.Label(root, bg='black')
        self.label.pack()
        self.status = tk.Label(root, anchor='w', font=('TkDefaultFont', 11))
        self.status.pack(fill='x')
        for key, step in (('<Right>', 1), ('d', 1), ('<Left>', -1), ('a', -1)):
            root.bind(key, lambda e, s=step: self.show(self.i + s))
        root.bind('<Home>', lambda e: self.show(0))
        root.bind('<End>', lambda e: self.show(len(self.paths) - 1))
        for key in ('q', '<Escape>'):
            root.bind(key, lambda e: root.destroy())
        self.show(0)

    def show(self, i):
        self.i = i % len(self.paths)  # wrap around at both ends
        path = self.paths[self.i]
        stem = os.path.splitext(os.path.basename(path))[0]
        boxes = read_labels(os.path.join(self.label_dir, stem + '.txt'))

        with Image.open(path) as im:
            img = im.convert('RGB')
        full_w, full_h = img.size
        img.thumbnail((self.max_w, self.max_h), Image.LANCZOS)
        W, H = img.size
        draw = ImageDraw.Draw(img)
        font = load_font(max(12, H // 45))
        line = max(2, H // 300)

        for c, xc, yc, w, h in boxes:
            color = COLORS[c % len(COLORS)]
            x0, y0, x1, y1 = (xc - w / 2) * W, (yc - h / 2) * H, (xc + w / 2) * W, (yc + h / 2) * H
            draw.rectangle([x0, y0, x1, y1], outline=color, width=line)
            text = self.names[c] if c < len(self.names) else str(c)
            tb = draw.textbbox((x0, y0), text, font=font)
            ty = y0 - (tb[3] - tb[1]) - 6 if y0 - (tb[3] - tb[1]) - 6 > 0 else y0
            tb = draw.textbbox((x0 + 3, ty), text, font=font)
            draw.rectangle([tb[0] - 3, tb[1] - 3, tb[2] + 3, tb[3] + 3], fill=color)
            draw.text((x0 + 3, ty), text, fill='black', font=font)

        self.photo = ImageTk.PhotoImage(img)  # keep a reference so Tk doesn't drop it
        self.label.configure(image=self.photo)
        self.root.title(f'{os.path.basename(path)}  ({self.i + 1}/{len(self.paths)})')
        note = '' if boxes or os.path.isfile(os.path.join(self.label_dir, stem + '.txt')) else '   [no label file]'
        self.status.configure(text=f'  {os.path.basename(path)}   {self.i + 1}/{len(self.paths)}   '
                                   f'{full_w}x{full_h}   {len(boxes)} boxes{note}      '
                                   f'<- / ->  previous / next     q  quit')


def main():
    parser = argparse.ArgumentParser(description='Preview YOLO annotations (left/right arrows to navigate)')
    parser.add_argument('--images', default=os.path.join(BOTTLE, 'images'), help='folder of images')
    parser.add_argument('--labels', default=os.path.join(BOTTLE, 'annotations'), help='folder of YOLO .txt labels')
    parser.add_argument('--classes', default=None,
                        help='classes.txt (one name per line); default: classes.txt in the labels folder')
    opt = parser.parse_args()

    paths = sorted(os.path.join(opt.images, f) for f in os.listdir(opt.images) if f.lower().endswith(EXTS))
    if not paths:
        raise SystemExit(f'No images found in {opt.images}')
    classes_file = opt.classes or os.path.join(opt.labels, 'classes.txt')
    names = [l.strip() for l in open(classes_file)] if os.path.isfile(classes_file) else []

    root = tk.Tk()
    Viewer(root, paths, opt.labels, names)
    root.mainloop()


if __name__ == '__main__':
    main()
