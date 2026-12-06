#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

# Usage: bash test.sh /path/to/VIGOR /path/to/checkpoint_best.pth [extra evaluate.py options]
DATA_ROOT="${1:?Please provide the prepared VIGOR root}"
CHECKPOINT="${2:?Please provide the RI-Loc checkpoint path}"
shift 2
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python evaluate.py \
    --data_root "${DATA_ROOT}" \
    --pretrain "${CHECKPOINT}" \
    --data_name VIGOR \
    --data_area crossarea \
    --savename cross_dgloc_ori_45 \
    --ori_range 45 \
    --rotate \
    --slice_num 4 \
    --num_workers 3 \
    --print_freq 500 \
    --ray_thr 4. \
    --rot_search_range 5. \
    --rot_search_step 0.5 \
    "$@"
