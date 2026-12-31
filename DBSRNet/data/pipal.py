import os
import torch
import numpy as np
import cv2


class PIPAL(torch.utils.data.Dataset):
    def __init__(self, dis_structure_path, dis_lbp_path=None, txt_file_name=None, transform=None, resize=False, size=None, flip=False):
        # 初始化 PIPAL 数据集类
        super(PIPAL, self).__init__()

        # 设置各个参数，包括路径、转换、是否翻转、调整大小等
        self.dis_structure_path = dis_structure_path  # 结构图像文件路径
        self.dis_lbp_path = dis_lbp_path  # LBP 图像文件路径
        self.txt_file_name = txt_file_name  # 包含图像文件名和分数的文本文件
        self.transform = transform  # 可能的图像转换
        self.flip = flip  # 是否进行图像翻转
        self.resize = resize  # 是否调整图像大小
        self.size = size  # 调整后的图像大小

        dis_files_data, score_data = [], []  # 初始化存储图像文件名和分数的列表

        # 名单已按参考图划分，保留文件顺序和真实扩展名。
        if txt_file_name is None:
            raise ValueError("A score list is required")
        with open(self.txt_file_name, encoding='utf-8-sig') as list_file:
            for row, line in enumerate(list_file, 1):
                if not line.strip():
                    continue
                try:
                    score, filename = line.strip().split(maxsplit=1)
                    score = float(score)
                    if not np.isfinite(score):
                        raise ValueError("Non-finite score")
                except ValueError as exc:
                    raise ValueError(f"{txt_file_name}:{row}: expected <MOS> <filename>") from exc
                dis_files_data.append(filename)
                score_data.append(score)

        if not score_data:
            raise ValueError(f"Empty score list: {txt_file_name}")
        score_data = np.asarray(score_data, dtype=np.float32).reshape(-1, 1)

        # 创建数据字典，包含图像文件名和分数
        self.data_dict = {'score_list': score_data, 'd_img_list': dis_files_data}

    def normalization(self, data):
        # 数据归一化函数
        range = np.max(data) - np.min(data)  # 计算数据范围
        return (data - np.min(data)) / range  # 归一化到 [0, 1]

    def __len__(self):
        # 返回数据集中样本的数量
        return len(self.data_dict['d_img_list'])

    def _read_image(self, root, filename, rgb):
        path = os.path.join(root, filename)
        # 兼容按原图名称记录、磁盘上统一转换为 BMP 的旧名单。
        if not os.path.isfile(path):
            bmp_path = os.path.splitext(path)[0] + '.bmp'
            if not os.path.isfile(bmp_path):
                raise FileNotFoundError(f"Image not found: {path}")
            path = bmp_path

        # 先读取字节，避免 Windows 下 OpenCV 无法处理中文路径。
        raw = np.fromfile(path, dtype=np.uint8)
        image = cv2.imdecode(raw, cv2.IMREAD_COLOR) if raw.size else None
        if image is None:
            raise ValueError(f"Cannot decode image: {path}")
        if rgb:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        if self.flip:
            image = np.fliplr(image).copy()
        if self.resize:
            image = cv2.resize(image, self.size)
        image = (image.astype(np.float32) / 255 - 0.5) / 0.5
        return image.transpose(2, 0, 1)

    def __getitem__(self, idx):
        filename = self.data_dict['d_img_list'][idx]
        sample = {
            'd_structure_img_org': self._read_image(self.dis_structure_path, filename, rgb=True),
            'score': self.data_dict['score_list'][idx],
            'd_img_name': os.path.splitext(filename)[0],
        }
        if self.dis_lbp_path:
            sample['d_lbp_img_org'] = self._read_image(self.dis_lbp_path, filename, rgb=False)

        # 如果存在任何转换，则应用于样本
        if self.transform:
            sample = self.transform(sample)

        # 返回处理后的样本字典
        return sample
