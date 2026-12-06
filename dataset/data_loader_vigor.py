"""VIGOR panorama evaluation with the original RI-Loc slice conventions."""
from pathlib import Path
import math

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from utils import utils as utl


SLICED_IMAGE_SIZE = (350, 350)
SATELLITE_IMAGE_SIZE = (630, 630)
Ref_Res_dict = {
    'NewYork': 0.113248,
    'Seattle': 0.100817,
    'SanFrancisco': 0.118141,
    'Chicago': 0.111262,
}


def image_to_tensor(image, size):
    """Resize RGB and apply the same ImageNet normalization as the training code."""
    image = cv2.resize(image, size, interpolation=cv2.INTER_LINEAR)
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32) * 255.
    scale = 1. / (np.array([0.229, 0.224, 0.225], dtype=np.float32) * 255.)
    image = (image.astype(np.float32) - mean) * scale
    return torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1)))


class VIGORLocation(Dataset):
    """One dataset item contains all slices of one panorama, plus evaluation GT.

    Uses precomputed mono_depth/*.npy, slice_ind.npy and orientation_rand.txt.
    The latter specifies the fixed synthetic test yaw, not an inferred heading.
    Camera positions/orientations returned here are used only by evaluate.py.
    """

    def __init__(self, root, rotation_range=45., cross_area=True, city_list=None,
                 train=False, slice_num=2, img_size_pano=350, img_size_sat=630):
        if train:
            raise ValueError('This release provides evaluation only; train must be False.')
        if slice_num < 2 or slice_num % 2:
            raise ValueError('slice_num must be even and at least two.')
        if not math.isfinite(rotation_range) or rotation_range < 0:
            raise ValueError('rotation_range must be finite and non-negative.')
        self.root = Path(root)
        self.rotation_range = rotation_range
        self.cross_area = cross_area
        self.slice_num = slice_num
        self.img_size_pano = img_size_pano
        self.img_size_sat = img_size_sat
        self.sat_cp_sz = 640
        self.city_list = list(city_list) if city_list else (
            ['SanFrancisco', 'Chicago'] if cross_area else list(Ref_Res_dict))
        unknown = set(self.city_list) - set(Ref_Res_dict)
        if unknown:
            raise ValueError(f'Unknown VIGOR cities: {sorted(unknown)}')
        self.image_list = []
        for city in self.city_list:
            split_name = ('pano_label_balanced__corrected.txt' if cross_area else
                          'same_area_balanced_test__corrected.txt')
            split_path = self.root / 'splits__corrected' / city / split_name
            yaw_path = self.root / 'slice_file' / city / 'orientation_rand.txt'
            yaws = {}
            if rotation_range != 0:
                with yaw_path.open() as f:
                    for line in f:
                        if line.strip():
                            flag, value = line.split()
                            value = float(value)
                            if not math.isfinite(value) or abs(value) > 1:
                                raise ValueError(f'Invalid normalized test yaw for {flag} in {yaw_path}')
                            yaws[flag] = value
            with split_path.open() as f:
                for line in f:
                    if not line.strip():
                        continue
                    parts = line.split()
                    if len(parts) < 4:
                        raise ValueError(f'Malformed split entry in {split_path}: {line!r}')
                    name, sat_name, dy, dx = parts[:4]
                    flag = name.split(',')[0]
                    if rotation_range and flag not in yaws:
                        raise KeyError(f'No fixed test yaw for {flag} in {yaw_path}')
                    self.image_list.append((city, yaws.get(flag, 0.), name, sat_name,
                                            float(dy), float(dx)))
        if not self.image_list:
            raise ValueError('The selected VIGOR evaluation split is empty.')

        ind_path = self.root / 'slice_file' / 'slice_ind.npy'
        self.ind_mtx_raw = np.load(ind_path).astype(np.float32)
        if self.ind_mtx_raw.ndim != 3 or self.ind_mtx_raw.shape[-1] != 2:
            raise ValueError(f'Expected slice_ind.npy shaped [H,W,2]: {ind_path}')
        ind = cv2.resize(self.ind_mtx_raw, (img_size_pano, img_size_pano),
                         interpolation=cv2.INTER_LINEAR)
        self.ind_mtx = 2 * torch.from_numpy(ind) / torch.tensor([2048, 1024]) - 1

    def __len__(self):
        return len(self.image_list)

    @staticmethod
    def read_rgb(path):
        image = cv2.imread(str(path))
        if image is None:
            raise FileNotFoundError(f'Cannot read image: {path}')
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    def __getitem__(self, idx):
        city, o_rand, p_name, sat_name, dy, dx = self.image_list[idx]
        pano_id = p_name.split(',')[0]
        sat = self.read_rgb(self.root / city / 'satellite' / sat_name)
        sat_h, sat_w = sat.shape[:2]
        if (sat_h, sat_w) != (self.sat_cp_sz, self.sat_cp_sz):
            raise ValueError(f'Expected 640x640 VIGOR satellite input, got {sat.shape}: {sat_name}')
        pano = self.read_rgb(self.root / city / 'panorama' / p_name)
        if pano.shape[:2] != (1024, 2048):
            pano = cv2.resize(pano, (2048, 1024))
        depth_path = self.root / city / 'mono_depth' / (Path(p_name).stem + '.npy')
        depth_array = np.load(depth_path).astype(np.float32)
        if depth_array.ndim != 2:
            raise ValueError(f'Expected a 2D panorama depth map: {depth_path}')
        depth = torch.from_numpy(depth_array).unsqueeze(0)
        yaw_deg = o_rand * self.rotation_range

        slice_imgs, sat_imgs, depthmaps, cam_xy = [], [], [], []
        for i in range(self.slice_num):
            heading = 180 - i * 360 / self.slice_num
            sat_img = utl.rotate_image(sat, -heading)
            sat_imgs.append(image_to_tensor(sat_img, (self.img_size_sat, self.img_size_sat)))
            rolled = np.roll(pano, int((heading - yaw_deg) / 360 * pano.shape[1]), axis=1)
            image = cv2.remap(rolled, self.ind_mtx_raw[..., 0], self.ind_mtx_raw[..., 1],
                              interpolation=cv2.INTER_LINEAR)
            slice_imgs.append(image_to_tensor(image, (self.img_size_pano, self.img_size_pano)))
            rolled_depth = torch.roll(depth, int(round((heading - yaw_deg) / 360 * depth.shape[2])), dims=2)
            depthmaps.append(F.grid_sample(rolled_depth.unsqueeze(0), self.ind_mtx.unsqueeze(0),
                                           mode='nearest', align_corners=True).squeeze(0))
            # Ground truth follows the same crop/rotation/resize as the satellite input.
            cx, cy = utl.rotate_point(sat_w / 2 - dx, sat_h / 2 + dy,
                                      sat_w / 2, sat_h / 2, -heading)
            cam_xy.append([cx / sat_w * self.img_size_sat, cy / sat_h * self.img_size_sat])

        p2m = Ref_Res_dict[city] * self.sat_cp_sz / self.img_size_sat
        yaw = math.radians(yaw_deg)
        orientation = torch.tensor([[math.cos(yaw), -math.sin(yaw)],
                                    [math.sin(yaw), math.cos(yaw)]], dtype=torch.float32)
        return (city, pano_id, torch.stack(slice_imgs), torch.stack(sat_imgs),
                torch.stack(depthmaps),
                self.ind_mtx.permute(2, 0, 1).unsqueeze(0).expand(self.slice_num, -1, -1, -1).contiguous(),
                torch.full((self.slice_num,), p2m, dtype=torch.float32),
                torch.tensor(cam_xy, dtype=torch.float32),
                orientation.unsqueeze(0).expand(self.slice_num, -1, -1),
                torch.tensor(yaw_deg, dtype=torch.float32), pano)
