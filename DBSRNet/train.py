import logging
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

from data.pipal import PIPAL
from evaluation import evaluate, evaluation_loader, format_metrics, read_checkpoint
from model.dbsrnet import DBSRNet
from options.train_options import TrainOptions
from utils.process_image import RandCrop, RandHorizontalFlip, ToTensor
from utils.util import setup_seed


def make_optimizer(model, opt):
    # 用完整模型枚举参数，避免漏掉 RFB、共享投影等可训练层。
    return torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=opt.learning_rate, weight_decay=opt.weight_decay,
    )


def train_epoch(model, loader, optimizer, scheduler, device):
    model.train()
    total_loss, count = 0.0, 0
    for batch in tqdm(loader, desc='Train'):
        images = batch['d_structure_img_org'].to(device)
        labels = batch['score'].to(device).reshape(-1)
        # 多个 patch 独立预测，共用该图像的 MOS。
        if images.ndim == 5:
            labels = labels.repeat_interleave(images.shape[1])
            images = images.flatten(0, 1)
        optimizer.zero_grad(set_to_none=True)
        prediction = model(images)
        loss = torch.nn.functional.mse_loss(prediction, labels)
        if not torch.isfinite(loss):
            raise FloatingPointError('Non-finite training loss')
        loss.backward()
        optimizer.step()
        scheduler.step()
        total_loss += loss.item() * labels.numel()
        count += labels.numel()
    if not count:
        raise ValueError('Training list is empty')
    return total_loss / count


def save_checkpoint(path: Path, model, optimizer, scheduler, epoch, patch_size):
    # last.pth 始终对应一个已完整写入的训练轮次。
    temp = path.with_suffix('.pth.tmp')
    torch.save({
        'epoch': epoch,
        'patch_size': patch_size,
        'model': model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'scheduler': scheduler.state_dict(),
    }, temp)
    temp.replace(path)


def train(opt):
    setup_seed(opt.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    opt.checkpoints_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(filename=opt.checkpoints_dir / 'log.txt', level=logging.INFO)
    dataset = PIPAL(
        dis_structure_path=opt.train_dis_structure_path, dis_lbp_path=None,
        txt_file_name=opt.train_list,
        transform=transforms.Compose([
            RandCrop(opt.crop_size, opt.num_crop), RandHorizontalFlip(), ToTensor(),
        ]),
    )
    train_loader = DataLoader(dataset, batch_size=opt.batch_size, shuffle=True,
                              num_workers=opt.num_workers, drop_last=False)
    val_loader = evaluation_loader(opt.val_dis_structure_path, opt.val_list, opt)

    state = read_checkpoint(opt.checkpoint) if opt.checkpoint else None
    patch_size = state['patch_size'] if state else opt.patch_size
    model = DBSRNet(patch_size=patch_size, pretrained=state is None).to(device)
    optimizer = make_optimizer(model, opt)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=opt.T_max, eta_min=opt.eta_min,
    )
    start_epoch = 1
    if state is not None:
        model.load_state_dict(state['model'], strict=True)
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        start_epoch = state['epoch'] + 1
        del state
        if start_epoch > opt.n_epoch:
            raise ValueError('n_epoch must exceed the saved epoch to resume training')

    for epoch in range(start_epoch, opt.n_epoch + 1):
        # 让打乱顺序和数据增强取决于轮次，续训时不重放第一轮的裁剪。
        setup_seed(opt.seed + epoch)
        loss = train_epoch(model, train_loader, optimizer, scheduler, device)
        report = f'Epoch {epoch}/{opt.n_epoch} / train MSE: {loss:.6f}'
        if epoch % opt.val_freq == 0 or epoch == opt.n_epoch:
            metrics, _, _ = evaluate(model, val_loader, opt, device)
            report += ' / validation ' + format_metrics(metrics)
        print(report, flush=True)
        logging.info(report)
        if epoch % opt.save_interval == 0 or epoch == opt.n_epoch:
            save_checkpoint(opt.checkpoints_dir / 'last.pth', model, optimizer,
                            scheduler, epoch, patch_size)


if __name__ == '__main__':
    train(TrainOptions().parse())
