import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import autocast
from model.model_utils import HeadingAwareProjector, SatProjector, OrientationDecoder
import utils.utils as utl


class CV_Match_Slice_Emb_Ori(nn.Module):
    def __init__(
            self,
            img_size_pano,
            img_size_sat,
            feat_dim=1024,
            bev_size=41,
            temperature=0.1,
            amp=False,
            ray_thr=4.,
            rot_search_range=5.,
            rot_search_step=0.5):
        super(CV_Match_Slice_Emb_Ori, self).__init__()
        self.img_size_pano = img_size_pano
        self.img_size_sat = img_size_sat
        self.feat_dim = feat_dim
        self.feat_ebd_dim = 256
        self.bev_size = bev_size
        self.ray_thr = ray_thr
        self.rot_search_range = rot_search_range
        self.rot_search_step = rot_search_step
        if not math.isfinite(ray_thr) or not 0 < ray_thr < 180:
            raise ValueError('ray_thr must be finite and between 0 and 180 degrees.')

        self.temperature = temperature

        self.amp = amp

        # 对地面描述子做self-attention
        feat_W = feat_H = img_size_pano // 14
        self.grd_proj = HeadingAwareProjector(feat_dim=feat_dim, desc_dim=self.feat_ebd_dim, feat_H=feat_H, feat_W=feat_W)
        # self.grd_self_proj = GroundProjector(feat_dim=feat_dim, desc_dim=self.feat_ebd_dim, feat_H=feat_H, feat_W=feat_W)
        # 对卫星描述子做self-attention
        self.sat_self_proj = SatProjector(feat_dim=feat_dim, desc_dim=self.feat_ebd_dim)

        self.ori_decoder = OrientationDecoder(feat_sz=bev_size, in_chans=self.feat_ebd_dim, amp=amp)

    def forward(self, query_features, reference_features, depthmaps, slice_ind,
                is_rotate=True, orientation=None):
        return self.localizaiton(query_features, reference_features, depthmaps,
                                 slice_ind, is_rotate, orientation)


    @torch.no_grad()
    def localizaiton(self, query_features, reference_features, depthmaps, slice_ind,
                    is_rotate=True, orientation=None):
        """Localize one panorama from its slices without ground-truth position.

        Depth is used only for validity filtering (0 < depth < 180 in the
        original depth encoding). No GT-projected satellite bounds are used.
        With is_rotate=False, orientation is an optional known heading prior;
        identity is used for north-aligned inputs when it is omitted.
        """
        if self.training:
            raise RuntimeError("Call model.eval() before localizaiton().")
        b, _, hs, ws = query_features.shape
        device = query_features.device
        if b < 2 or b % 2:
            raise ValueError("Use an even number of slices (at least two) per panorama.")
        if reference_features.shape[0] != b or depthmaps.shape[0] != b or slice_ind.shape[0] != b:
            raise ValueError("Feature, depth and slice-coordinate batches must agree.")

        with autocast(enabled=self.amp):
            yy, xx = torch.meshgrid(
                torch.linspace(-1 + 1 / hs, 1 - 1 / hs, hs, device=device),
                torch.linspace(-1 + 1 / ws, 1 - 1 / ws, ws, device=device),
                indexing='ij')
            grid = torch.stack((xx, yy), dim=-1).unsqueeze(0).expand(b, -1, -1, -1)
            dp_val = F.grid_sample(depthmaps.float(), grid, align_corners=False).reshape(b, -1)
            slice_coor = F.grid_sample(slice_ind.float(), grid, mode='nearest', align_corners=True)
            slice_coor = slice_coor.permute(0, 2, 3, 1).contiguous()
            grd_feat = F.normalize(self.grd_proj(query_features, slice_coor), dim=1)
            ref_feat = F.normalize(self.sat_self_proj(reference_features), dim=1)
            scores = torch.einsum('bdn,bdm->bnm', grd_feat, ref_feat)
            match_idx = scores.argmax(dim=-1)
            sh, sw = reference_features.shape[-2:]
            if (sh, sw) != (self.bev_size, self.bev_size):
                raise ValueError("Satellite feature grid does not match bev_size.")
            block_size = self.img_size_sat / self.bev_size
            sat_coor = torch.stack(((match_idx % sw + 0.5) * block_size,
                                    (match_idx // sw + 0.5) * block_size), dim=-1).float()
            sin_cos = self.ori_decoder(grd_feat.reshape(b, -1, hs, ws),
                                       ref_feat.reshape(b, -1, sh, sw))

        slice_coor = slice_coor.reshape(b, -1, 2).float()
        sin_cos = F.normalize(sin_cos.float(), dim=1, eps=1e-8)
        yaw_center = torch.rad2deg(torch.atan2(sin_cos[:, 0], sin_cos[:, 1])).median()
        valid_mask = (torch.isfinite(dp_val) & (dp_val > 0) & ~self.invalid_depth(dp_val)
                      & torch.isfinite(slice_coor).all(dim=-1)
                      & torch.isfinite(sat_coor).all(dim=-1))
        valid_count = valid_mask.sum().float()
        zero = valid_count.new_zeros(())
        output = {
            'pd_cam_loc': sat_coor.new_full((2,), float('nan')),
            'pred_orientations': sat_coor.new_full((b, 2, 2), float('nan')),
            'pred_yaw_deg': zero.new_tensor(float('nan')),
            'valid_mask': valid_mask,
            'sat_coor': sat_coor,
            'inlier_msk': torch.zeros(int(valid_count.item()), dtype=torch.bool, device=device),
            'inlier_ratio': zero, 'valid_ray_num': valid_count,
            'inlier_ray_num': zero, 'ray_angle_coverage': zero,
            'ray_angle_occupied_bin_num': zero,
            'ray_angle_bin_num': zero.new_tensor(180.),
            'status': 'insufficient_valid_rays',
        }
        if valid_count < 2:
            return output

        if is_rotate:
            if not math.isfinite(float(self.rot_search_step)) or self.rot_search_step <= 0:
                raise ValueError("rot_search_step must be finite and positive.")
            if not math.isfinite(float(self.rot_search_range)) or self.rot_search_range < 0:
                raise ValueError("rot_search_range must be finite and non-negative.")
            offsets = (torch.zeros(1, device=device) if self.rot_search_range == 0 else
                       torch.arange(-self.rot_search_range, self.rot_search_range,
                                    self.rot_search_step, device=device))
            angles = torch.deg2rad(yaw_center + offsets)
            candidate_rotations = []
            for angle in angles:
                rotation = torch.stack((torch.stack((angle.cos(), -angle.sin())),
                                        torch.stack((angle.sin(), angle.cos()))))
                candidate_rotations.append(rotation.unsqueeze(0).expand(b, -1, -1))
        else:
            if orientation is None:
                orientation = torch.eye(2, device=device).unsqueeze(0).expand(b, -1, -1)
            orientation = orientation.to(device=device, dtype=torch.float32)
            if orientation.shape != (b, 2, 2) or not torch.isfinite(orientation).all():
                raise ValueError("Known orientation must be finite and shaped [slices, 2, 2].")
            candidate_rotations = [orientation]

        best_num = -1
        output['status'] = 'no_valid_intersection'
        for rotation in candidate_rotations:
            try:
                result = self.ray_for_camera(sat_coor, slice_coor, valid_mask, rotation,
                                             ang_thr=self.ray_thr)
            except torch.linalg.LinAlgError:
                continue
            cam_loc, in_msk, in_coor, pano_xy, stats, valid_coor, valid_pano_xy = result
            count = int(in_msk.sum().item())
            if count < 2 or not torch.isfinite(cam_loc).all() or count <= best_num:
                continue
            best_num = count
            output.update({
                'pd_cam_loc': cam_loc,
                'pred_orientations': rotation,
                'pred_yaw_deg': torch.rad2deg(torch.atan2(rotation[0, 1, 0], rotation[0, 0, 0])),
                'inlier_msk': in_msk,
                'best_coor': in_coor, 'pano_xy': pano_xy,
                'valid_coor': valid_coor, 'valid_pano_xy': valid_pano_xy,
                'inlier_ratio': stats['inlier_ratio'],
                'valid_ray_num': stats['valid_ray_num'],
                'inlier_ray_num': stats['inlier_ray_num'],
                'ray_angle_coverage': stats['angle_coverage'],
                'ray_angle_occupied_bin_num': stats['occupied_bin_num'],
                'ray_angle_bin_num': stats['bin_num'],
                'status': 'ok',
            })
        return output


    def ray_for_camera(
            self,
            loc_coor,
            heading_view,
            valid_msk,
            orientation=None,
            ang_thr=5.,
            angle_bin_size_deg=2.):
        # Merge slice matches into the unrotated satellite frame before RANSAC.
        B, N, _ = loc_coor.shape
        device = loc_coor.device

        loc_coor = loc_coor.reshape([B*N, 2])
        img_cent = (self.img_size_sat / 2) * torch.ones_like(loc_coor)

        rot_yaw = (torch.arange(B, device=device)*360/B-180)
        rot_yaw = rot_yaw.unsqueeze(1).expand(B, N).flatten()

        cam_agl = torch.arange(B, device=device)[..., None]

        local_x = heading_view[:, :, 0]
        theta = local_x * torch.pi + cam_agl*360/B*(torch.pi/180)

        dx = torch.sin(theta).unsqueeze(-1)
        dy = -torch.cos(theta).unsqueeze(-1)
        vec_dir = torch.cat([dx, dy], dim=-1)
        if not orientation is None:
            vec_dir = vec_dir @ orientation.transpose(1, 2)

        vec_dir = vec_dir.reshape([B*N, 2])

        valid_msk = valid_msk.flatten()
        loc_coor = loc_coor[valid_msk]
        vec_dir = vec_dir[valid_msk]
        img_cent = img_cent[valid_msk]
        rot_yaw = rot_yaw[valid_msk]

        loc_coor = utl.rotate_points_vec(loc_coor, img_cent, rot_yaw)
        pano_xy_all = heading_view.clone()
        pano_xy_all[:, :, 0] -= (B//2 - cam_agl)*2/B
        pano_xy_all = pano_xy_all.reshape([B*N, 2])
        pano_xy_all = pano_xy_all[valid_msk]
        pano_xy_all[pano_xy_all > 1] = pano_xy_all[pano_xy_all > 1] - 2
        pano_xy_all[pano_xy_all < -1] = 2 + pano_xy_all[pano_xy_all < -1]

        cam_loc, in_msk = utl.ransac_ray_intersection(loc_coor, vec_dir, angle_thresh_deg=ang_thr)

        in_loc_coor = loc_coor[in_msk]
        in_vec_dir = vec_dir[in_msk]
        pano_xy = pano_xy_all[in_msk]

        if int(in_msk.sum()) >= 2:
            cam_loc = utl.intersect_rays(in_loc_coor, in_vec_dir)
        else:
            cam_loc = loc_coor.new_full((2,), float('nan'))

        valid_ray_num = torch.tensor(loc_coor.shape[0], device=device, dtype=loc_coor.dtype)
        inlier_ray_num = in_msk.sum().to(dtype=loc_coor.dtype)
        inlier_ratio = inlier_ray_num / valid_ray_num.clamp(min=1.)

        bin_size = max(float(angle_bin_size_deg), 1e-6)
        bin_num = int(math.ceil(360. / bin_size))
        if in_loc_coor.numel() > 0 and torch.isfinite(cam_loc).all():
            rel_vec = in_loc_coor - cam_loc.unsqueeze(0)
            angles = torch.rad2deg(torch.atan2(rel_vec[:, 1], rel_vec[:, 0]))
            angles = torch.remainder(angles, 360.)
            angle_bins = torch.floor(angles / bin_size).long().clamp(0, bin_num - 1)
            occupied_bins = torch.zeros(bin_num, device=device, dtype=torch.bool)
            occupied_bins[angle_bins] = True
            occupied_bin_num = occupied_bins.sum().to(dtype=loc_coor.dtype)
        else:
            occupied_bin_num = torch.tensor(0., device=device, dtype=loc_coor.dtype)

        ray_stats = {
            'inlier_ratio': inlier_ratio,
            'valid_ray_num': valid_ray_num,
            'inlier_ray_num': inlier_ray_num,
            'angle_coverage': occupied_bin_num / float(bin_num),
            'occupied_bin_num': occupied_bin_num,
            'bin_num': torch.tensor(bin_num, device=device, dtype=loc_coor.dtype),
        }

        return cam_loc, in_msk, in_loc_coor, pano_xy, ray_stats, loc_coor, pano_xy_all


    def invalid_depth(self, dpval):
        return dpval >= 180



