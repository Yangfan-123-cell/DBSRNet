"""训练期验证与独立测试共用的图像级评估。"""

import logging
from pathlib import Path

import numpy as np
import torch
from scipy.stats import kendalltau, pearsonr, spearmanr
from torch.utils.data import DataLoader

from data.pipal import PIPAL
from utils.process_image import ToTensor


def read_checkpoint(path: Path) -> dict:
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if not isinstance(checkpoint, dict) or 'model' not in checkpoint or 'patch_size' not in checkpoint:
        raise ValueError(
            f'{path} is not a full DBSRNet checkpoint. Older two-module checkpoints '
            'lack the RFB and projection weights. Use a full checkpoint or retrain.'
        )
    return checkpoint


def evaluation_loader(image_dir, score_list, opt, **dataset_options):
    dataset = PIPAL(
        dis_structure_path=image_dir, dis_lbp_path=None,
        txt_file_name=score_list, transform=ToTensor(), **dataset_options,
    )
    # 保留原始尺寸，裁剪后再把大小不同的图像组成 batch。
    return DataLoader(dataset, batch_size=opt.batch_size, num_workers=opt.num_workers,
                      shuffle=False, drop_last=False, collate_fn=list)


def random_crop(image, size, rng):
    height, width = image.shape[-2:]
    if min(height, width) < size:
        raise ValueError(f'Image {height}x{width} is smaller than crop size {size}')
    top = rng.integers(height - size + 1)
    left = rng.integers(width - size + 1)
    return image[:, top:top + size, left:left + size]


def quality_metrics(predictions, targets):
    predictions = np.asarray(predictions, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    if predictions.size == 0 or predictions.shape != targets.shape:
        raise ValueError('Need one prediction per image in a nonempty score list')
    if not np.isfinite(predictions).all() or not np.isfinite(targets).all():
        raise ValueError('Non-finite predictions or MOS')
    rmse = np.sqrt(np.mean((predictions - targets) ** 2))
    if np.ptp(predictions) == 0 or np.ptp(targets) == 0:
        logging.warning('Correlations are undefined for constant predictions or scores')
        return dict(SROCC=np.nan, PLCC=np.nan, KROCC=np.nan, RMSE=rmse)
    return dict(SROCC=spearmanr(predictions, targets)[0],
                PLCC=pearsonr(predictions, targets)[0],
                KROCC=kendalltau(predictions, targets)[0], RMSE=rmse)


@torch.inference_mode()
def evaluate(model, loader, opt, device):
    model.eval()
    predictions, targets = [], []
    rng = np.random.default_rng(opt.seed)
    for batch in loader:
        # 按图分配随机数，使不同 batch size 看到相同的裁剪位置。
        generators = [np.random.default_rng(rng.integers(2**63 - 1)) for _ in batch]
        total = torch.zeros(len(batch), device=device)
        for _ in range(opt.n_ensemble):
            crops = [random_crop(item['d_structure_img_org'], opt.crop_size, generator)
                     for item, generator in zip(batch, generators)]
            total += model(torch.stack(crops).to(device))
        predictions.extend((total / opt.n_ensemble).cpu().tolist())
        targets.extend(item['score'].item() for item in batch)
    return quality_metrics(predictions, targets), predictions, targets


def format_metrics(metrics):
    return ' / '.join(f'{key}: {value:.4f}' for key, value in metrics.items())
