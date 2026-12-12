import argparse
import glob
import os
import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr

# ECE 253 changes:
#   - folders are command-line arguments instead of hard-coded paths
#   - outputs and labels are matched by file stem, any image extension
#   - ssim(..., multichannel=True) was removed from scikit-image; now channel_axis=2
parser = argparse.ArgumentParser(description='PSNR/SSIM of restored images vs. reference images')
parser.add_argument('--pred_dir', default='results/predict/J/', help='restored images (eval.py J/ folder)')
parser.add_argument('--label_dir', default='../Dataset/UIE/UIEBD/test/label/', help='reference images')
opt = parser.parse_args()

EXTS = ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')
labels = {os.path.splitext(f)[0]: os.path.join(opt.label_dir, f)
          for f in os.listdir(opt.label_dir) if f.lower().endswith(EXTS)}

p = 0
s = 0
k = 0
for item in sorted(glob.glob(os.path.join(opt.pred_dir, '*'))):
    if not item.lower().endswith(EXTS):
        continue
    stem = os.path.splitext(os.path.basename(item))[0]
    if stem not in labels:
        print('No reference for', item, '- skipped')
        continue

    k += 1
    im1 = Image.open(item).convert('RGB')
    im2 = Image.open(labels[stem]).convert('RGB')

    (h, w) = im2.size
    im1 = im1.resize((h, w))

    im1 = np.array(im1)
    im2 = np.array(im2)

    psnr_score = psnr(im1, im2)
    ssim_score = ssim(im1, im2, channel_axis=2)
    print(item, psnr_score, ssim_score)
    p += psnr_score
    s += ssim_score

if k == 0:
    raise SystemExit('No matching image pairs found.')
print('Images: {}'.format(k))
print('Mean PSNR: {:.4f}'.format(p / k))
print('Mean SSIM: {:.4f}'.format(s / k))
