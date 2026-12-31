from .base_options import BaseOptions, positive_int


class TrainOptions(BaseOptions):
    def initialize(self):
        super().initialize()
        parser = self._parser
        parser.add_argument('--train_dis_structure_path', '--train_dis_path', required=True)
        parser.add_argument('--train_list', required=True)
        parser.add_argument('--val_dis_structure_path', '--val_dis_path', required=True)
        parser.add_argument('--val_list', required=True)
        parser.add_argument('--patch_size', type=int, choices=[8, 16], default=16)
        parser.add_argument('--num_crop', type=positive_int, default=1)
        parser.add_argument('--n_epoch', type=positive_int, default=200)
        parser.add_argument('--save_interval', type=positive_int, default=2)
        parser.add_argument('--val_freq', type=positive_int, default=1)
        parser.add_argument('--learning_rate', type=float, default=1e-4)
        parser.add_argument('--weight_decay', type=float, default=1e-5)
        parser.add_argument('--T_max', type=positive_int, default=50, help='Cosine schedule T_max in iterations')
        parser.add_argument('--eta_min', type=float, default=0.0)
