import torch
import numpy as np


def crop_image(top, left, new_h, new_w, img=None):
    b, c, h, w = img.shape
    tmp_img = img[ : , : , top: top + new_h, left: left + new_w]
    return tmp_img

_IMAGE_KEYS = ('d_structure_img_org', 'd_lbp_img_org')


class RandCrop(object):
    def __init__(self, patch_size, num_crop):
        if patch_size < 1 or num_crop < 1:
            raise ValueError("patch_size and num_crop must be positive")
        self.patch_size = patch_size
        self.num_crop = num_crop

    def __call__(self, sample):
        _, h, w = sample['d_structure_img_org'].shape
        side = self.patch_size
        if min(h, w) < side:
            raise ValueError(f"{sample['d_img_name']}: image {h}x{w} is too small for crop {side}x{side}")

        # 所有图像通道共用裁剪坐标，允许裁到最右、最下边界。
        positions = [(np.random.randint(h - side + 1), np.random.randint(w - side + 1))
                     for _ in range(self.num_crop)]
        sample = sample.copy()
        for key in _IMAGE_KEYS:
            if key not in sample:
                continue
            image = sample[key]
            if image.shape[-2:] != (h, w):
                raise ValueError(f"{sample['d_img_name']}: image and LBP sizes differ")
            crops = [image[:, y:y + side, x:x + side] for y, x in positions]
            # 多个裁剪分别送入网络，不能直接混合不同位置的像素。
            sample[key] = crops[0] if self.num_crop == 1 else np.stack(crops)
        return sample

def five_point_crop(idx, d_structure_img, d_lbp_img, config):
    new_h = 224
    new_w = 224
    if len(d_structure_img.shape) == 3:   
        c, h, w = d_structure_img.shape
    else:
        b, c, h, w = d_structure_img.shape
    center_h = h // 2
    center_w = w // 2
    if idx == 0:
        top = 0
        left = 0
    elif idx == 1:
        top = 0
        left = w - new_w
    elif idx == 2:
        top = h - new_h
        left = 0
    elif idx == 3:
        top = h - new_h
        left = w - new_w
    elif idx == 4:
        top = center_h - new_h // 2
        left = center_w - new_w // 2
    elif idx == 5:
        left = 0
        top = center_h - new_h // 2
    elif idx == 6:
        left = w - new_w
        top = center_h - new_h // 2
    elif idx == 7:
        top = 0
        left = center_w - new_w // 2
    elif idx == 8:
        top = h - new_h
        left = center_w - new_w // 2
    if len(d_structure_img.shape) == 3:   
        d_structure_img_org = d_structure_img[: , top: top + new_h, left: left + new_w]
        d_lbp_img_org = d_lbp_img[: , top: top + new_h, left: left + new_w]
    else:
        d_structure_img_org = d_structure_img[ :,: , top: top + new_h, left: left + new_w]
        d_lbp_img_org = d_lbp_img[ :,: , top: top + new_h, left: left + new_w]
    return d_structure_img_org, d_lbp_img_org

class RandCrop_fivepoints(object):
    def __init__(self, patch_size, num_crop, config):
        self.patch_size = patch_size
        self.num_crop = num_crop
        self.config = config
    def __call__(self, sample):
        # r_img : C x H x W (numpy)
        r_img, d_img = sample['r_img_org'], sample['d_img_org']
        score = sample['score']

        for idx in range(5):
            r_img, d_img = five_point_crop(idx, d_img, r_img, self.config)
            if idx == 0:
                ret_r_img = r_img.unsqueeze(0)
                ret_d_img = d_img.unsqueeze(0)
            else:
                ret_r_img = torch.cat((ret_r_img, r_img.unsqueeze(0)),dim=0)
                ret_d_img = torch.cat((ret_d_img, d_img.unsqueeze(0)),dim=0)

        sample = {
            'r_img_org': ret_r_img,
            'd_img_org': ret_d_img,
            'score': score
        }

        return sample

class RandCrop_points(object):
    def __init__(self, patch_size, num_crop, config):
        self.patch_size = patch_size
        self.num_crop = num_crop
        self.config = config
    def __call__(self, sample):
        # r_img : C x H x W (numpy)
        r_img, d_img = sample['r_img_org'], sample['d_img_org']
        score = sample['score']
        d_img_name = sample['d_img_name']

        c, h, w = d_img.shape
        new_h = self.patch_size
        new_w = self.patch_size

        for idx in range(self.num_crop):
            if self.num_crop == 5 or self.num_crop == 9:
                r_img_org, d_img_org = five_point_crop(idx, d_img, r_img, self.config)
            else:
                top = np.random.randint(0, h - new_h)
                left = np.random.randint(0, w - new_w)
                r_img_org = r_img[:, top: top + new_h, left: left + new_w]
                d_img_org = d_img[:, top: top + new_h, left: left + new_w]
            if idx == 0:
                ret_r_img = r_img_org.unsqueeze(0)
                ret_d_img = d_img_org.unsqueeze(0)
            else:
                ret_r_img = torch.cat((ret_r_img, r_img_org.unsqueeze(0)),dim=0)
                ret_d_img = torch.cat((ret_d_img, d_img_org.unsqueeze(0)),dim=0)

        sample = {
            'r_img_org': ret_r_img,
            'd_img_org': ret_d_img,
            'score': score, 'd_img_name':d_img_name
        }

        return sample

class Normalize(object):
    def __init__(self, mean, var):
        self.mean = mean
        self.var = var

    def __call__(self, sample):
        # r_img: C x H x W (numpy)
        r_img, d_img = sample['r_img_org'], sample['d_img_org']
        score = sample['score']
        d_img_name = sample['d_img_name']

        r_img = (r_img - self.mean) / self.var
        d_img = (d_img - self.mean) / self.var

        sample = {'r_img_org': r_img, 'd_img_org': d_img, 'score': score, 'd_img_name':d_img_name}
        return sample


class RandHorizontalFlip(object):
    def __call__(self, sample):
        if np.random.random() > 0.5:
            sample = sample.copy()
            for key in _IMAGE_KEYS:
                if key in sample:
                    # CHW 和 NCHW 的最末维都是宽度。
                    sample[key] = np.flip(sample[key], axis=-1).copy()
        return sample


class ToTensor(object):
    def __call__(self, sample):
        sample = sample.copy()
        for key in _IMAGE_KEYS:
            if key in sample:
                sample[key] = torch.from_numpy(np.ascontiguousarray(sample[key], dtype=np.float32))
        sample['score'] = torch.as_tensor(sample['score'], dtype=torch.float32)
        return sample
