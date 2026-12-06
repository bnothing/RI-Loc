"""Evaluate RI-Loc on VIGOR, using GT only after localization."""
import argparse
import csv
import json
import logging
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data_root', required=True, help='Root of the prepared VIGOR dataset')
    parser.add_argument('--data_name', choices=['VIGOR'], default='VIGOR')
    parser.add_argument('--data_area', choices=['crossarea', 'samearea'], default='crossarea')
    parser.add_argument('--cities', nargs='+', default=None, help='Optional subset of evaluation cities')
    parser.add_argument('--pretrain', '--checkpoint', dest='pretrain', required=True,
                        help='RI-Loc checkpoint (bare or wrapped state_dict)')
    parser.add_argument('--dinov2_weights', default=None,
                        help='Optional local DINOv2 ViT-L/14 checkpoint; otherwise use torch.hub cache/download')
    parser.add_argument('--savename', default='vigor_evaluation')
    parser.add_argument('--output_dir', default=None, help='Defaults to checkpoints/<savename>')
    parser.add_argument('--slice_num', type=int, default=2)
    parser.add_argument('--img_size_pano', type=int, default=350)
    parser.add_argument('--img_size_sat', type=int, default=630)
    parser.add_argument('--emb_size', type=int, default=1024)
    parser.add_argument('--ori_range', type=float, default=45.,
                        help='Maximum synthetic input yaw in degrees; use 0 with --known_orientation')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--rotate', dest='rotate', action='store_true', help='Estimate unknown heading (default)')
    mode.add_argument('--known_orientation', dest='rotate', action='store_false', help='Use north-aligned panoramas')
    parser.set_defaults(rotate=True)
    parser.add_argument('--ray_thr', type=float, default=4.)
    parser.add_argument('--rot_search_range', type=float, default=5., help='Search [-range, +range), degrees')
    parser.add_argument('--rot_search_step', type=float, default=0.5)
    parser.add_argument('--num_workers', type=int, default=3)
    parser.add_argument('--feature_batch_size', type=int, default=2, help='DINO images per forward pass')
    parser.add_argument('--max_samples', type=int, default=None, help='Optional smoke-test sample limit')
    parser.add_argument('--print_freq', type=int, default=100)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--amp', action='store_true', help='Mixed precision in the matching network')
    args = parser.parse_args(argv)
    if args.slice_num < 2 or args.slice_num % 2:
        parser.error('--slice_num must be even and at least 2')
    if args.img_size_pano <= 0 or args.img_size_pano % 14 or args.img_size_sat <= 0 or args.img_size_sat % 14:
        parser.error('Image sizes must be positive multiples of 14')
    if args.emb_size != 1024:
        parser.error('The released DINOv2 ViT-L/14 extractor uses --emb_size 1024')
    if not np.isfinite(args.ori_range) or args.ori_range < 0:
        parser.error('--ori_range must be finite and non-negative')
    if not args.rotate and args.ori_range != 0:
        parser.error('--known_orientation requires --ori_range 0 (north-aligned input)')
    if not np.isfinite(args.ray_thr) or not 0 < args.ray_thr < 180:
        parser.error('--ray_thr must be finite and between 0 and 180')
    if not np.isfinite(args.rot_search_range) or args.rot_search_range < 0:
        parser.error('--rot_search_range must be finite and non-negative')
    if not np.isfinite(args.rot_search_step) or args.rot_search_step <= 0:
        parser.error('--rot_search_step must be finite and positive')
    if args.num_workers < 0 or args.feature_batch_size < 1 or args.print_freq < 1:
        parser.error('Invalid worker count, feature batch size or print frequency')
    if args.max_samples is not None and args.max_samples < 1:
        parser.error('--max_samples must be positive')
    return args


def seed_worker(worker_id):
    seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(seed)
    random.seed(seed)


def summarize_errors(errors, yaw_errors):
    """Failed localizations contribute infinity to errors and count in recalls."""
    errors = np.asarray(errors, dtype=np.float64)
    yaw_errors = np.asarray(yaw_errors, dtype=np.float64)
    success = np.isfinite(errors)
    finite_yaws = yaw_errors[np.isfinite(yaw_errors)]

    def finite_or_none(value):
        return float(value) if np.isfinite(value) else None

    return {
        'num_samples': int(errors.size),
        'num_success': int(success.sum()),
        'num_failed': int((~success).sum()),
        'mean_error_m': finite_or_none(np.mean(errors)),
        'median_error_m': finite_or_none(np.median(errors)),
        'mean_error_success_m': float(np.mean(errors[success])) if success.any() else None,
        'median_error_success_m': float(np.median(errors[success])) if success.any() else None,
        'recall_1m_percent': float(np.mean(errors < 1.) * 100),
        'recall_3m_percent': float(np.mean(errors < 3.) * 100),
        'recall_5m_percent': float(np.mean(errors < 5.) * 100),
        'yaw_error_mean_deg': float(np.mean(finite_yaws)) if finite_yaws.size else None,
        'yaw_error_median_deg': float(np.median(finite_yaws)) if finite_yaws.size else None,
        'failure_policy': 'Failed localization has infinite position error and is a recall miss; '
                          'non-finite aggregate metrics are JSON null. Success-only metrics are explicit.',
    }


@torch.inference_mode()
def evaluate(args):
    # Imports here keep --help available without loading MMCV or a pretrained backbone.
    from dataset.data_loader_vigor import VIGORLocation
    from model.CV_Match_model import CV_Match_Slice_Emb_Ori
    from model.model_utils import DinoExtractor
    from utils.checkpoint import load_pretrain

    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable. Check the PyTorch/CUDA installation or use --device cpu.')
    if args.amp and device.type != 'cuda':
        raise ValueError('--amp requires CUDA.')
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)

    output_dir = Path(args.output_dir or (Path('checkpoints') / args.savename))
    output_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger('ri_loc.evaluate')
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    for handler in (logging.StreamHandler(), logging.FileHandler(output_dir / 'evaluate.log', encoding='utf-8')):
        handler.setFormatter(logging.Formatter('%(asctime)s %(message)s'))
        logger.addHandler(handler)
    logger.info('Arguments: %s', vars(args))

    dataset = VIGORLocation(args.data_root, rotation_range=args.ori_range,
                            cross_area=args.data_area == 'crossarea', city_list=args.cities,
                            slice_num=args.slice_num, img_size_pano=args.img_size_pano,
                            img_size_sat=args.img_size_sat)
    if args.max_samples is not None:
        dataset = Subset(dataset, range(min(args.max_samples, len(dataset))))
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=args.num_workers,
                        pin_memory=device.type == 'cuda', worker_init_fn=seed_worker,
                        generator=torch.Generator().manual_seed(args.seed))
    model = CV_Match_Slice_Emb_Ori(
        args.img_size_pano, args.img_size_sat, feat_dim=args.emb_size,
        bev_size=args.img_size_sat // 14, amp=args.amp, ray_thr=args.ray_thr,
        rot_search_range=args.rot_search_range, rot_search_step=args.rot_search_step)
    model = load_pretrain(model, args.pretrain).to(device).eval()
    extractor = DinoExtractor(args.dinov2_weights).to(device).eval()

    def extract(images):
        return torch.cat([extractor(chunk) for chunk in images.split(args.feature_batch_size)], dim=0)

    errors, yaw_errors = [], []
    start = time.perf_counter()
    result_path = output_dir / 'results.txt'
    with result_path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f, delimiter='\t', lineterminator='\n')
        writer.writerow(['panoId', 'loc_error_m', 'inlier_ratio', 'coverage', 'valid_ray_num',
                         'inlier_ray_num', 'occupied_bin_num', 'angle_bin_num', 'city',
                         'pred_x', 'pred_y', 'gt_x', 'gt_y', 'pred_yaw_deg', 'gt_yaw_deg',
                         'yaw_error_deg', 'status'])
        for index, batch in enumerate(loader, 1):
            cities, ids, query, reference, depth, slice_ind, p2m, gt_positions, _, gt_yaw, _ = batch
            query = query.squeeze(0).to(device)
            reference = reference.squeeze(0).to(device)
            depth = depth.squeeze(0).to(device)
            slice_ind = slice_ind.squeeze(0).to(device)
            # GT position, yaw and metric scale are deliberately absent from this call.
            output = model.localizaiton(extract(query), extract(reference), depth,
                                        slice_ind, is_rotate=args.rotate)
            predicted = output['pd_cam_loc'].detach().cpu()
            gt = gt_positions[0, args.slice_num // 2]
            error = (float(torch.linalg.vector_norm(predicted - gt)) * float(p2m[0, 0])
                     if output['status'] == 'ok' else float('inf'))
            pred_yaw = float(output['pred_yaw_deg'])
            true_yaw = float(gt_yaw[0])
            yaw_error = abs((pred_yaw - true_yaw + 180.) % 360. - 180.)
            errors.append(error)
            yaw_errors.append(yaw_error)

            def scalar(key):
                return float(output[key].detach().cpu().item())

            writer.writerow([ids[0], f'{error:.6f}', f"{scalar('inlier_ratio'):.6f}",
                             f"{scalar('ray_angle_coverage'):.6f}",
                             int(scalar('valid_ray_num')), int(scalar('inlier_ray_num')),
                             int(scalar('ray_angle_occupied_bin_num')), int(scalar('ray_angle_bin_num')),
                             cities[0], float(predicted[0]), float(predicted[1]), float(gt[0]), float(gt[1]),
                             pred_yaw, true_yaw, yaw_error, output['status']])
            if index % args.print_freq == 0 or index == len(loader):
                f.flush()
                logger.info('[%d/%d] mean=%.3fm median=%.3fm failures=%d', index, len(loader),
                            np.mean(errors), np.median(errors), int(np.sum(~np.isfinite(errors))))

    summary = summarize_errors(errors, yaw_errors)
    summary['elapsed_seconds'] = time.perf_counter() - start
    summary['config'] = vars(args)
    summary['valid_mask_policy'] = 'Finite depth in (0,180); no GT-projected bounds.'
    summary['coverage_angle_bin_size_deg'] = 2.
    summary_path = output_dir / 'summary.json'
    with summary_path.open('w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, allow_nan=False)
    logger.info('Summary:\n%s', json.dumps(summary, indent=2, allow_nan=False))
    logger.info('Saved %s and %s', result_path, summary_path)
    return summary


if __name__ == '__main__':
    evaluate(parse_args())
