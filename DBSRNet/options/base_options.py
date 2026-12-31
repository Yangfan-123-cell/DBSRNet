import argparse
from pathlib import Path


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


class BaseOptions:
    def __init__(self):
        self._parser = argparse.ArgumentParser()

    def initialize(self):
        parser = self._parser
        parser.add_argument('--checkpoints_dir', type=Path, default=Path('checkpoints'))
        parser.add_argument('--name', default='dbsrnet')
        parser.add_argument('--checkpoint', type=Path, help='Full checkpoint to resume or evaluate')
        parser.add_argument('--seed', type=int, default=1919)
        parser.add_argument('--num_workers', type=int, default=0)
        parser.add_argument('--batch_size', type=positive_int, default=8)
        parser.add_argument('--n_ensemble', type=positive_int, default=20, help='Random crops per evaluation image')
        parser.add_argument('--crop_size', type=int, choices=[224], default=224)

    def parse(self):
        self.initialize()
        opt = self._parser.parse_args()
        opt.checkpoints_dir = opt.checkpoints_dir / opt.name
        return opt
