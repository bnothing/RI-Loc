"""Strict inference checkpoint loading for bare or DDP state dictionaries."""
from collections.abc import Mapping
from pathlib import Path

import torch


def load_pretrain(model, checkpoint_path):
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f'Checkpoint not found: {checkpoint_path}')
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    if not isinstance(checkpoint, Mapping):
        raise ValueError('Expected a state dictionary or a checkpoint containing state_dict.')
    state_dict = checkpoint.get('state_dict', checkpoint)
    if not isinstance(state_dict, Mapping):
        raise ValueError('checkpoint["state_dict"] must be a mapping.')
    state_dict = {key.removeprefix('module.'): value for key, value in state_dict.items()}
    # Missing/extra tensors must be reported, rather than keeping random parameters.
    model.load_state_dict(state_dict, strict=True)
    return model
