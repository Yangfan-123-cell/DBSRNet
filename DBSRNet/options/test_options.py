from .base_options import BaseOptions, positive_int


class TestOptions(BaseOptions):
    def initialize(self):
        super().initialize()
        parser = self._parser
        parser.add_argument('--test_structure_path', '--test_dis_path', required=True)
        parser.add_argument('--test_list', required=True)
        parser.add_argument('--test_file_name', default='scores.txt')
        parser.add_argument('--flip', action='store_true')
        parser.add_argument('--resize', action='store_true')
        parser.add_argument('--size', type=positive_int, default=224)
