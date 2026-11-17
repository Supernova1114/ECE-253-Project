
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

        with torch.no_grad():
            j_out, t_out = model(input)
            a_out = get_A(input).to(device)

            j_out_np = np.clip(torch_to_np(j_out), 0, 1)
            t_out_np = np.clip(torch_to_np(t_out), 0, 1)
            a_out_np = np.clip(torch_to_np(a_out), 0, 1)
            my_save_image(name[0], j_out_np, opt.output_folder + 'J/')
            my_save_image(name[0], t_out_np, opt.output_folder + 'T/')
            my_save_image(name[0], a_out_np, opt.output_folder + 'A/')

eval()

