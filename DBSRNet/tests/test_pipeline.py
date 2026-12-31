"""离线检查训练、验证与独立测试路径，无需下载权重或数据集。"""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import torch

from data.pipal import PIPAL
from evaluation import evaluate, evaluation_loader, read_checkpoint
from model.dbsrnet import DBSRNet
from model.deform_regressor import Pixel_Prediction
from test import run_test
from train import make_optimizer, save_checkpoint, train_epoch
from utils.process_image import RandCrop, RandHorizontalFlip, ToTensor


class PipelineTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        rng = np.random.default_rng(17)
        for idx in range(3):
            image = rng.integers(256, size=(224 + idx, 224 + 2 * idx, 3), dtype=np.uint8)
            cv2.imencode('.bmp', image)[1].tofile(self.root / f'{idx}.bmp')
        self.scores = self.root / 'scores.txt'
        self.scores.write_text('1  0.bmp\n2 1.bmp\n3 2.bmp', encoding='utf-8')
        self.opt = SimpleNamespace(
            test_structure_path=self.root, test_list=self.scores, test_file_name='out.txt',
            resize=False, size=224, flip=False, batch_size=2, num_workers=0,
            crop_size=224, n_ensemble=2, seed=17, learning_rate=1e-4, weight_decay=1e-5,
            checkpoints_dir=self.root, checkpoint=self.root / 'last.pth',
        )

    def test_crop_and_horizontal_flip(self):
        sample = PIPAL(self.root, txt_file_name=self.scores)[0]
        crops = RandCrop(224, 2)(sample)
        with patch('numpy.random.random', return_value=0.75):
            flipped = RandHorizontalFlip()(crops)
        actual = ToTensor()(flipped)['d_structure_img_org']
        self.assertEqual(tuple(actual.shape), (2, 3, 224, 224))
        np.testing.assert_array_equal(actual[0].numpy(), sample['d_structure_img_org'][:, :, ::-1])

    def test_incomplete_checkpoint_is_rejected(self):
        torch.save({'regressor_model_state_dict': {}}, self.opt.checkpoint)
        with self.assertRaisesRegex(ValueError, 'full DBSRNet checkpoint'):
            read_checkpoint(self.opt.checkpoint)

    def test_pooling_matches_weighted_mean(self):
        head = Pixel_Prediction(inchannels=4, outchannels=2)
        inputs = torch.randn(2, 4, 3, 3)
        features = head.down_channel(inputs)
        scores = head.conv(features)
        weights = head.conv_attent[0](features).sigmoid()
        expected = (scores * weights).sum((2, 3)) / weights.sum((2, 3))
        torch.testing.assert_close(head(*inputs.chunk(2, dim=1)), expected)
        with torch.no_grad():
            head.conv_attent[0].bias.fill_(-1000)
        self.assertTrue(torch.isfinite(head(*inputs.chunk(2, dim=1))).all())

    def test_full_model_updates_and_round_trip(self):
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        torch.manual_seed(17)
        model = DBSRNet(pretrained=False).to(device)
        optimizer = make_optimizer(model, self.opt)
        self.assertIsInstance(optimizer, torch.optim.AdamW)
        self.assertEqual(
            {id(p) for group in optimizer.param_groups for p in group['params']},
            {id(p) for p in model.parameters() if p.requires_grad},
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 50)
        params = [model.rfb.branch0[0].conv.weight, model.conv1x1_4.weight]
        before = [p.detach().clone() for p in params]
        batch = {'d_structure_img_org': torch.randn(1, 2, 3, 224, 224),
                 'score': torch.tensor([[1.]])}
        train_epoch(model, [batch], optimizer, scheduler, device)
        for param, old in zip(params, before):
            self.assertTrue(torch.isfinite(param.grad).all())
            self.assertFalse(torch.equal(old, param))
        self.assertFalse(model.vit.training or model.resnet50.training)
        self.assertTrue(all(p.grad is None for net in (model.vit, model.resnet50)
                            for p in net.parameters()))

        loader = evaluation_loader(self.root, self.scores, self.opt)
        _, predictions, targets = evaluate(model, loader, self.opt, device)
        self.assertEqual(targets, [1, 2, 3])
        self.assertFalse(model.rfb.training)
        save_checkpoint(self.opt.checkpoint, model, optimizer, scheduler, 1, 16)
        run_test(self.opt)
        restored = np.loadtxt(self.root / self.opt.test_file_name, delimiter=',')
        np.testing.assert_allclose(restored[:, 0], predictions, rtol=1e-6, atol=1e-7)
        np.testing.assert_array_equal(restored[:, 1], targets)


if __name__ == '__main__':
    unittest.main()
