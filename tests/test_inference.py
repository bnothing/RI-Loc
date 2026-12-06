"""Focused checks for GT-free localization, geometry and metric accounting."""
import csv
import inspect
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np
import torch
from torch import nn

from dataset.data_loader_vigor import VIGORLocation
from evaluate import parse_args, summarize_errors, evaluate
from model.CV_Match_model import CV_Match_Slice_Emb_Ori
from utils.checkpoint import load_pretrain


class Projector(nn.Module):
    def forward(self, features, *args):
        return features.flatten(2)


class Orientation(nn.Module):
    def forward(self, query, reference):
        return query.new_tensor([[0., 1.]]).expand(query.shape[0], -1)


def small_model():
    # No network weights are needed to exercise the matching/masking/search contract.
    model = CV_Match_Slice_Emb_Ori.__new__(CV_Match_Slice_Emb_Ori)
    nn.Module.__init__(model)
    model.grd_proj = Projector()
    model.sat_self_proj = Projector()
    model.ori_decoder = Orientation()
    model.bev_size = 2
    model.img_size_sat = 28
    model.amp = False
    model.ray_thr = 4.
    model.rot_search_range = 0.
    model.rot_search_step = .5
    return model.eval()


def write_fixture(root, position=(0, 0)):
    city = 'SanFrancisco'
    split = root / 'splits__corrected' / city
    split.mkdir(parents=True)
    (split / 'pano_label_balanced__corrected.txt').write_text(
        f'pano.jpg sat.png {position[0]} {position[1]}\n')
    (root / 'slice_file' / city).mkdir(parents=True)
    (root / 'slice_file' / city / 'orientation_rand.txt').write_text('pano 0\n')
    coords = np.zeros((4, 4, 2), dtype=np.float32)
    coords[..., 0] = np.linspace(768, 1280, 4)[None, :]
    coords[..., 1] = np.linspace(384, 640, 4)[:, None]
    np.save(root / 'slice_file' / 'slice_ind.npy', coords)
    for directory in ('panorama', 'satellite'):
        (root / city / directory).mkdir(parents=True)
    cv2.imwrite(str(root / city / 'panorama/pano.jpg'), np.full((1024, 2048, 3), 127, np.uint8))
    cv2.imwrite(str(root / city / 'satellite/sat.png'), np.full((640, 640, 3), 127, np.uint8))


class InferenceTests(unittest.TestCase):
    def test_mask_uses_finite_coordinates_without_depth_or_gt(self):
        parameters = inspect.signature(CV_Match_Slice_Emb_Ori.localizaiton).parameters
        self.assertNotIn('positions', parameters)
        self.assertNotIn('depthmaps', parameters)
        self.assertNotIn('dp_val', inspect.getsource(CV_Match_Slice_Emb_Ori.localizaiton))
        self.assertNotIn('gt_sat_coor', inspect.getsource(CV_Match_Slice_Emb_Ori.localizaiton))
        model = small_model()
        query = torch.randn(2, 3, 2, 2)
        slice_ind = torch.zeros(2, 2, 2, 2)
        zero = torch.tensor(0.)

        def candidate(loc, heading, mask, rotation, **kwargs):
            count = int(mask.sum())
            stats = dict(inlier_ratio=torch.tensor(1.), valid_ray_num=torch.tensor(float(count)),
                         inlier_ray_num=torch.tensor(float(count)), angle_coverage=zero,
                         occupied_bin_num=zero, bin_num=torch.tensor(180.))
            points = torch.zeros(count, 2)
            return (torch.tensor([14., 14.]), torch.ones(count, dtype=torch.bool),
                    points, points, stats, points, points)

        model.ray_for_camera = Mock(side_effect=candidate)
        output = model(query, query, slice_ind)
        self.assertEqual(output['status'], 'ok')
        self.assertTrue(output['valid_mask'].all())
        self.assertEqual(int(output['valid_ray_num']), 8)
        self.assertEqual(model.ray_for_camera.call_args.kwargs['ang_thr'], 4.)

        partially_invalid = slice_ind.clone()
        partially_invalid[0, :, 0, 0] = float('nan')
        filtered = model.localizaiton(query, query, partially_invalid)
        self.assertEqual(int(filtered['valid_ray_num']), 7)
        self.assertFalse(filtered['valid_mask'][0, 0])

        nonfinite = model.localizaiton(query, query, torch.full_like(slice_ind, float('nan')))
        self.assertEqual(nonfinite['status'], 'insufficient_valid_rays')
        self.assertFalse(nonfinite['valid_mask'].any())
        self.assertTrue(torch.isnan(nonfinite['pd_cam_loc']).all())
        self.assertEqual(model.ray_for_camera.call_count, 2)

    def test_best_rotation_mask_and_stats_are_kept_together(self):
        model = small_model()
        model.rot_search_range = .5
        model.rot_search_step = .5
        query = torch.randn(2, 3, 2, 2)

        def candidate(loc, heading, mask, rotation, **kwargs):
            angle = float(torch.rad2deg(torch.atan2(rotation[0, 1, 0], rotation[0, 0, 0])))
            count = 6 if angle < 0 else 2
            inliers = torch.arange(8) < count
            stats = dict(inlier_ratio=torch.tensor(count / 8), valid_ray_num=torch.tensor(8.),
                         inlier_ray_num=torch.tensor(float(count)), angle_coverage=torch.tensor(.1),
                         occupied_bin_num=torch.tensor(18.), bin_num=torch.tensor(180.))
            points = torch.zeros(8, 2)
            return torch.tensor([angle, angle]), inliers, points[inliers], points[inliers], stats, points, points

        model.ray_for_camera = Mock(side_effect=candidate)
        output = model.localizaiton(query, query, torch.zeros(2, 2, 2, 2))
        self.assertAlmostEqual(float(output['pred_yaw_deg']), -.5, places=5)
        self.assertEqual(int(output['inlier_msk'].sum()), 6)
        self.assertEqual(int(output['inlier_ray_num']), 6)
        self.assertAlmostEqual(float(output['inlier_ratio']), .75)

    def test_actual_ray_merging_and_intersection(self):
        torch.manual_seed(7)
        model = small_model()
        model.img_size_sat = 630
        b, n = 2, 20
        heading = torch.zeros(b, n, 2)
        heading[:, :, 0] = torch.linspace(-.2, .2, n)
        theta = heading[:, :, 0] * torch.pi + torch.arange(b)[:, None] * torch.pi
        directions = torch.stack((theta.sin(), -theta.cos()), -1)
        camera = torch.tensor([310., 320.])
        points = camera - torch.linspace(30, 100, n)[None, :, None] * directions
        from utils.utils import rotate_points_vec
        undo_yaw = -((torch.arange(b) * 360 / b - 180)[:, None].expand(b, n).flatten())
        local_points = rotate_points_vec(points.reshape(-1, 2), torch.full((b * n, 2), 315.), undo_yaw)
        result = model.ray_for_camera(local_points.reshape(b, n, 2), heading,
                                      torch.ones(b, n, dtype=torch.bool),
                                      torch.eye(2).unsqueeze(0).expand(b, -1, -1), ang_thr=4.)
        self.assertTrue(torch.allclose(result[0], camera, atol=1e-3))
        self.assertEqual(int(result[1].sum()), b * n)

    def test_parallel_rays_report_failure(self):
        model = small_model()
        query = torch.ones(2, 3, 2, 2)
        output = model.localizaiton(query, query, torch.zeros(2, 2, 2, 2))
        self.assertEqual(output['status'], 'no_valid_intersection')
        self.assertTrue(torch.isnan(output['pd_cam_loc']).all())

    def test_backbone_attention_can_run_on_cpu_with_xformers_installed(self):
        from model.DINOv2.layers.attention import MemEffAttention, Attention
        attention = MemEffAttention(32, num_heads=4).eval()
        reference = Attention(32, num_heads=4).eval()
        reference.load_state_dict(attention.state_dict())
        features = torch.randn(1, 8, 32)
        self.assertTrue(torch.allclose(attention(features), reference(features)))

    def test_strict_checkpoint_loading_and_ddp_prefix(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'model.pth'
            model = nn.Linear(2, 2)
            original = {key: value.clone() for key, value in model.state_dict().items()}
            torch.save({'state_dict': {'module.' + key: value for key, value in original.items()}}, path)
            restored = load_pretrain(nn.Linear(2, 2), path)
            for key, value in original.items():
                self.assertTrue(torch.equal(value, restored.state_dict()[key]))
            torch.save({'weight': original['weight']}, path)
            with self.assertRaises(RuntimeError):
                load_pretrain(nn.Linear(2, 2), path)

    def test_failed_predictions_count_as_recall_misses(self):
        summary = summarize_errors([.5, 2., float('inf')], [1., 2., float('nan')])
        self.assertIsNone(summary['mean_error_m'])
        self.assertEqual(summary['median_error_m'], 2.)
        self.assertEqual(summary['num_failed'], 1)
        self.assertAlmostEqual(summary['recall_3m_percent'], 200 / 3)

    def test_evaluation_entry_outputs_metrics_without_gt_model_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_fixture(root)
            self.assertFalse((root / 'SanFrancisco/mono_depth').exists())
            (root / 'slice_file/SanFrancisco/orientation_rand.txt').unlink()
            args = parse_args(['--data_root', str(root), '--pretrain', 'unused.pth',
                               '--cities', 'SanFrancisco', '--known_orientation', '--ori_range', '0',
                               '--device', 'cpu', '--num_workers', '0', '--max_samples', '1',
                               '--output_dir', str(root / 'evaluation')])

            class Extractor(nn.Module):
                def __init__(self, *args, **kwargs):
                    super().__init__()

                def forward(self, image):
                    return image

            class Matcher(nn.Module):
                def __init__(self, *args, **kwargs):
                    super().__init__()

                def localizaiton(self, query, reference, slice_ind, is_rotate):
                    return {'pd_cam_loc': torch.tensor([315., 315.]),
                            'pred_yaw_deg': torch.tensor(0.), 'status': 'ok',
                            **{key: torch.tensor(value) for key, value in {
                                'inlier_ratio': .5, 'ray_angle_coverage': .2, 'valid_ray_num': 10,
                                'inlier_ray_num': 5, 'ray_angle_occupied_bin_num': 36,
                                'ray_angle_bin_num': 180}.items()}}

            with patch('model.model_utils.DinoExtractor', Extractor), \
                    patch('model.CV_Match_model.CV_Match_Slice_Emb_Ori', Matcher), \
                    patch('utils.checkpoint.load_pretrain', lambda model, path: model):
                summary = evaluate(args)
            self.assertEqual(summary['mean_error_m'], 0.)
            self.assertEqual(summary['valid_mask_policy'],
                             'Finite viewing and matched satellite coordinates; no depth or GT-projected bounds.')
            self.assertEqual(summary['recall_1m_percent'], 100.)
            self.assertTrue((root / 'evaluation/summary.json').is_file())
            with (root / 'evaluation/results.txt').open() as f:
                rows = list(csv.DictReader(f, delimiter='\t'))
            self.assertEqual(len(rows), 1)
            self.assertEqual(float(rows[0]['inlier_ratio']), .5)
            self.assertEqual(float(rows[0]['coverage']), .2)
            self.assertEqual(rows[0]['status'], 'ok')


if __name__ == '__main__':
    unittest.main()
