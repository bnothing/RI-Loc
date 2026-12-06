import math
import cv2
import numpy as np
import torch
import torch.nn.functional as F

def rotate_image(img, angle):
    """
    img   : numpy image [H,W,C] or [H,W]
    angle : 旋转角度（度）
            正值 = 逆时针
    """

    H, W = img.shape[:2]
    center = (W // 2, H // 2)

    # 生成旋转矩阵
    M = cv2.getRotationMatrix2D(center, angle, scale=1.0)

    rotated = cv2.warpAffine(
        img,
        M,
        (W, H),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0
    )

    return rotated


def rotate_point(x, y, x_c, y_c, theta):
    # 旋转矩阵
    theta = theta * (np.pi/180)
    rotation_matrix = np.array([[np.cos(theta), np.sin(theta)],
                                [-np.sin(theta), np.cos(theta)]])
    # 计算相对中心点的坐标
    relative_coords = np.array([x - x_c, y - y_c])
    # 应用旋转矩阵
    rotated_coords = rotation_matrix.dot(relative_coords)
    # 计算旋转后的坐标
    x_new = rotated_coords[0] + x_c
    y_new = rotated_coords[1] + y_c
    return x_new, y_new


def desc_l2norm(desc: torch.Tensor) -> torch.Tensor:
    """
    L2-normalize descriptors with shape [N, C] or [N, C, H, W]
    """
    return F.normalize(desc, p=2, dim=1, eps=1e-10)


def intersect_rays(pt, direction, eps=1e-8):
    """
    pt:  [B, 2]
    direction: [B, 2]

    return:
        x: [2]   最小二乘交点
    """

    # 1. 归一化方向
    d = direction / (direction.norm(dim=1, keepdim=True) + eps)

    # 2. 构造投影矩阵 A_i = I - d d^T
    I = torch.eye(2, device=pt.device).unsqueeze(0)  # [1,2,2]

    d_outer = d.unsqueeze(2) @ d.unsqueeze(1)        # [B,2,2]
    A = I - d_outer                                  # [B,2,2]

    # 3. 求和
    A_sum = A.sum(dim=0)                             # [2,2]
    b_sum = (A @ pt.unsqueeze(-1)).sum(dim=0)        # [2,1]

    # 4. 解线性系统
    x = torch.linalg.solve(A_sum, b_sum).squeeze(-1)

    return x


def rotate_points_vec(pt, center, theta_deg):
    """
    pt:     [N,2]
    center: [N,2]
    theta_deg: [N] (degree)

    return:
        rotated_pt: [N,2]
    """

    # degree → radian
    theta = torch.deg2rad(theta_deg)

    cos_t = torch.cos(theta)
    sin_t = torch.sin(theta)

    # 平移到原点
    p = pt - center   # [N,2]

    # 旋转（避免构造 Nx2x2 矩阵，更快）
    x = p[:, 0]
    y = p[:, 1]

    x_rot = cos_t * x - sin_t * y
    y_rot = sin_t * x + cos_t * y

    rotated = torch.stack([x_rot, y_rot], dim=-1)

    # 平移回去
    rotated = rotated + center

    return rotated


def cross2d(a, b):
    """2D cross product"""
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def ransac_ray_intersection(
    pt,          # [N,2]
    direction,   # [N,2]
    num_iter=100,
    angle_thresh_deg=5.0,
):
    """
    Find intersection supported by maximum rays.

    Returns:
        best_point: [2]
        inlier_mask: [N]
    """

    device = pt.device
    N = pt.shape[0]

    # --------------------------------------------------
    # normalize direction
    # --------------------------------------------------
    direction = torch.nn.functional.normalize(direction, dim=-1)

    # --------------------------------------------------
    # sample ray pairs
    # --------------------------------------------------
    idx = torch.randint(0, N, (num_iter, 2), device=device)

    p1 = pt[idx[:, 0]]
    p2 = pt[idx[:, 1]]

    d1 = direction[idx[:, 0]]
    d2 = direction[idx[:, 1]]

    # --------------------------------------------------
    # compute intersections
    # --------------------------------------------------
    denom = cross2d(d1, d2)

    valid_pair = torch.abs(denom) > 1e-6

    diff = p2 - p1

    t1 = cross2d(diff, d2) / (denom + 1e-8)

    intersections = p1 + t1[:, None] * d1  # [K,2]

    # invalid pairs → NaN
    intersections[~valid_pair] = float("nan")

    # --------------------------------------------------
    # compute angular error (vectorized)
    # --------------------------------------------------
    # vector from ray origin → intersection
    vec = intersections[:, None, :] - pt[None, :, :]  # [K,N,2]

    vec = torch.nn.functional.normalize(vec, dim=-1)

    # cosine between direction and vec
    cos_angle = (vec * direction[None]).sum(-1)  # [K,N]

    cos_thresh = torch.cos(
        torch.deg2rad(torch.tensor(angle_thresh_deg, device=device))
    )

    inliers = cos_angle > cos_thresh

    # --------------------------------------------------
    # count consensus
    # --------------------------------------------------
    scores = inliers.sum(dim=1)

    best_idx = torch.argmax(scores)

    best_point = intersections[best_idx]
    best_inliers = inliers[best_idx]

    return best_point, best_inliers

