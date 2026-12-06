
from __future__ import print_function
import argparse
import os
# ECE 253 change: removed hard-coded os.environ['CUDA_VISIBLE_DEVICES'] = '1' (GPU 1 does not exist on a
# single-GPU machine). Select a GPU with the CUDA_VISIBLE_DEVICES env var if needed.
from torch.utils.data import DataLoader
from net.net import net
from data import get_eval_set
from utils import *


parser = argparse.ArgumentParser(description='PyTorch USUIR')
parser.add_argument('--testBatchSize', type=int, default=1, help='testing batch size')
parser.add_argument('--gpu_mode', type=bool, default=True)
parser.add_argument('--threads', type=int, default=4, help='number of threads for data loader to use')
parser.add_argument('--rgb_range', type=int, default=1, help='maximum value of RGB')
parser.add_argument('--data_test', type=str, default='../Dataset/UIE/UIEBD/test/image')
# ECE 253 change: labels are unused at inference; defaults to --data_test when omitted
parser.add_argument('--label_test', type=str, default=None)
parser.add_argument('--model', default='final_weight/UIEBD_final.pth', help='Pretrained base model')
parser.add_argument('--output_folder', type=str, default='results/predict/')
# ECE 253 change: downscale large inputs so they fit in GPU memory (0 = always full resolution)
parser.add_argument('--max_size', type=int, default=2048,
                    help='resize so the longest side is at most this many pixels (0 disables)')
# ECE 253 change: save outputs at the input's original size (so annotations on the originals line up)
parser.add_argument('--keep_size', action=argparse.BooleanOptionalAction, default=True,
                    help='resize outputs back to the original image size (--no-keep_size keeps max_size outputs)')

opt = parser.parse_args()
if opt.label_test is None:
    opt.label_test = opt.data_test
# ECE 253 change: tolerate a missing trailing slash (paths are joined by string concatenation below)
opt.output_folder = os.path.join(opt.output_folder, '')

# ECE 253 change: use the GPU when available, otherwise fall back to CPU
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('===> Using device:', device)

print('===> Loading datasets')
test_set = get_eval_set(opt.data_test, opt.label_test)
testing_data_loader = DataLoader(dataset=test_set, num_workers=opt.threads, batch_size=1, shuffle=False)

print('===> Building model')

model = net().to(device)
model.load_state_dict(torch.load(opt.model, map_location=device))
print('Pre-trained model is loaded.')


def eval():
    torch.set_grad_enabled(False)
    model.eval()
    print('\nEvaluation:')

    # ECE 253 change: os.makedirs creates missing parent folders (os.mkdir crashed on e.g. results/predict/)
    for sub in ('J/', 'A/', 'T/'):
        os.makedirs(opt.output_folder + sub, exist_ok=True)

    for batch in testing_data_loader:
        with torch.no_grad():
            input, label, name = batch[0], batch[1], batch[2]

            print(name)

        input = input.to(device)

        # ECE 253 change: full-resolution 20 MP photos run out of GPU memory; downscale (keeps aspect ratio)
        h, w = input.shape[-2:]
        if opt.max_size > 0 and max(h, w) > opt.max_size:
            scale = opt.max_size / max(h, w)
            input = torch.nn.functional.interpolate(input, size=(round(h * scale), round(w * scale)),
                                                    mode='bicubic', antialias=True, align_corners=False)
            input = input.clamp(0, 1)
            print('  resized {}x{} -> {}x{}'.format(w, h, input.shape[-1], input.shape[-2]))

        with torch.no_grad():
            j_out, t_out = model(input)
            a_out = get_A(input).to(device)

            # ECE 253 change: upscale J/T/A back to the original resolution after a max_size downscale
            if opt.keep_size and tuple(j_out.shape[-2:]) != (h, w):
                j_out, t_out, a_out = (torch.nn.functional.interpolate(x, size=(h, w), mode='bicubic',
                                                                       align_corners=False)
                                       for x in (j_out, t_out, a_out))
                print('  output resized back to {}x{}'.format(w, h))

            j_out_np = np.clip(torch_to_np(j_out), 0, 1)
            t_out_np = np.clip(torch_to_np(t_out), 0, 1)
            a_out_np = np.clip(torch_to_np(a_out), 0, 1)
            # ECE 253 change: always save lossless PNG (saving as .jpg used lossy JPEG quality 75)
            out_name = os.path.splitext(name[0])[0] + '.png'
            my_save_image(out_name, j_out_np, opt.output_folder + 'J/')
            my_save_image(out_name, t_out_np, opt.output_folder + 'T/')
            my_save_image(out_name, a_out_np, opt.output_folder + 'A/')

eval()

