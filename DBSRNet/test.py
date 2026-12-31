import numpy as np
import torch

from evaluation import evaluate, evaluation_loader, format_metrics, read_checkpoint
from model.dbsrnet import DBSRNet
from options.test_options import TestOptions
from utils.util import setup_seed


def run_test(opt):
    setup_seed(opt.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    checkpoint = read_checkpoint(opt.checkpoint or opt.checkpoints_dir / 'last.pth')
    model = DBSRNet(patch_size=checkpoint['patch_size'], pretrained=False)
    model.load_state_dict(checkpoint['model'], strict=True)
    del checkpoint
    model.to(device)

    loader = evaluation_loader(
        opt.test_structure_path, opt.test_list, opt,
        resize=opt.resize, size=(opt.size, opt.size), flip=opt.flip,
    )
    metrics, predictions, targets = evaluate(model, loader, opt, device)
    print('Test / ' + format_metrics(metrics))
    opt.checkpoints_dir.mkdir(parents=True, exist_ok=True)
    np.savetxt(opt.checkpoints_dir / opt.test_file_name,
               np.column_stack((predictions, targets)), delimiter=',', fmt='%.9g')


if __name__ == '__main__':
    run_test(TestOptions().parse())
