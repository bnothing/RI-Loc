import math
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import autocast
from torch.hub import load_state_dict_from_url
from mmcv.ops.multi_scale_deform_attn import MultiScaleDeformableAttention
from mmcv.cnn.bricks.transformer import FFN
from model.DINOv2.model_dinov2 import vit_large
from model.swin_transformer import SwinTransformer
from att_layers.transformer import Transformer_self_att
from utils.utils import desc_l2norm

class DinoExtractor(nn.Module):
    """
    DINOv2 Feature Extractor using a ViT-L/14 backbone.
    """

    def __init__(self, dinov2_weights=None):
        super().__init__()

        # Define DINOv2 extractor parameters
        self.dino_channels = 1024
        self.dino_downfactor = 14
        self.amp_dtype = torch.float16  # Define float precision

        if dinov2_weights is None:
            dinov2_weights = load_state_dict_from_url(
                "https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_pretrain.pth",
                map_location="cpu"
            )

            # dinov2_weights = torch.load("./saved_models/dinov2_vitl14_pretrain.pth", map_location="cpu")

        elif isinstance(dinov2_weights, (str, Path)):
            dinov2_weights = torch.load(dinov2_weights, map_location='cpu', weights_only=True)

        vit_kwargs = dict(
            img_size=518,
            patch_size=14,
            init_values=1.0,
            ffn_layer="mlp",
            block_chunks=0,
        )

        self.dinov2_vitl14 = vit_large(**vit_kwargs)
        self.dinov2_vitl14.load_state_dict(dinov2_weights, strict=True)
        self.dinov2_vitl14.requires_grad_(False)
        self.dinov2_vitl14.eval()
        self.dinov2_vitl14.to(self.amp_dtype)

    def forward(self, x):
        B, C, H, W = x.shape
        # Ensure spatial dimensions are divisible by dino_downfactor
        x = x[:, :, : self.dino_downfactor * (H // self.dino_downfactor),
            : self.dino_downfactor * (W // self.dino_downfactor)]

        dtype = self.amp_dtype if x.is_cuda else torch.float32
        self.dinov2_vitl14.to(dtype=dtype)
        with torch.no_grad():
            features = self.dinov2_vitl14.forward_features(x.to(dtype))
            features = features["x_norm_patchtokens"].permute(0, 2, 1).reshape(B, self.dino_channels, H // self.dino_downfactor, W // self.dino_downfactor).float()

        return features


class BasicBlock(nn.Module):
    '''Pre-activation version of the BasicBlock.'''
    expansion = 1

    def __init__(self, in_planes, planes, stride=1, bn=True, padding_mode='zeros'):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False, padding_mode=padding_mode)
        self.bn1 = nn.BatchNorm2d(planes) if bn else nn.Identity()
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False, padding_mode=padding_mode)
        self.bn2 = nn.BatchNorm2d(planes) if bn else nn.Identity()

        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(nn.Conv2d(in_planes, self.expansion * planes, kernel_size=1, stride=stride, bias=False))

    def forward(self, x, relu=True):
        shortcut = self.shortcut(x) if hasattr(self, 'shortcut') else x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += shortcut
        if relu:
            out = F.relu(out)
        return out


class DeepResBlock_desc(torch.nn.Module):
    def __init__(self, bn, last_dim, in_channels, block_dims, add_posEnc, norm_desc, padding_mode='zeros'):
        super().__init__()

        self.norm_desc = norm_desc

        self.resblock1 = BasicBlock(in_channels, block_dims[0], stride=1, bn=bn, padding_mode=padding_mode)
        self.resblock2 = BasicBlock(block_dims[0], block_dims[1], stride=1, bn=bn, padding_mode=padding_mode)
        self.resblock3 = BasicBlock(block_dims[1], block_dims[2], stride=1, bn=bn, padding_mode=padding_mode)
        self.resblock4 = BasicBlock(block_dims[2], last_dim, stride=1, bn=bn, padding_mode=padding_mode)
        self.att_layer = Transformer_self_att(d_model=block_dims[2], num_layers=3, add_posEnc=add_posEnc)

    def forward(self, feature_volume):
        x = self.resblock1(feature_volume)
        x = self.resblock2(x)
        x = self.resblock3(x)
        x = self.att_layer(x)
        x = self.resblock4(x, relu=False)

        if self.norm_desc:
            x = desc_l2norm(x)

        return x


class img_self_attention(nn.Module):
    def __init__(self, device, feat_H, feat_W, embed_dim):
        super(img_self_attention, self).__init__()
        self.device = device

        self.embed_dim = embed_dim
        self.feat_H = feat_H
        self.feat_W = feat_W

        grd_row_self_ = np.linspace(0, 1, feat_H)
        grd_col_self_ = np.linspace(0, 1, feat_W)
        grd_row_self, grd_col_self = np.meshgrid(grd_row_self_, grd_col_self_, indexing='ij')

        self.register_buffer('grd_reference_points', torch.stack(
            (torch.tensor(grd_col_self), torch.tensor(grd_row_self)), -1
        ).view(-1, 2).unsqueeze(1).float(), persistent=False)
        self.register_buffer('grd_spatial_shape', torch.tensor([[feat_H, feat_W]]), persistent=False)
        self.register_buffer('level_start_index', torch.tensor([0]), persistent=False)

        self.grd_attention_self = MultiScaleDeformableAttention(embed_dims=embed_dim, num_heads=8, num_levels=1, num_points=4, batch_first=True)

    def forward(self, query):
        bs = query.size()[0]
        residual = query

        value = query

        grd_reference_points = self.grd_reference_points.unsqueeze(0).repeat(bs, 1, 1, 1)
        grd_bev = self.grd_attention_self(query=query, value=value, reference_points=grd_reference_points, spatial_shapes=self.grd_spatial_shape, level_start_index=self.level_start_index)

        return grd_bev + residual


class img_cross_attention(nn.Module):
    def __init__(self, device, feat_H, feat_W, embed_dim):
        super(img_cross_attention, self).__init__()
        self.device = device

        self.embed_dim = embed_dim
        self.feat_H = feat_H
        self.feat_W = feat_W

        grd_row_self_ = np.linspace(0, 1, feat_H)
        grd_col_self_ = np.linspace(0, 1, feat_W)
        grd_row_self, grd_col_self = np.meshgrid(grd_row_self_, grd_col_self_, indexing='ij')

        self.register_buffer('grd_reference_points', torch.stack(
            (torch.tensor(grd_col_self), torch.tensor(grd_row_self)), -1
        ).view(-1, 2).unsqueeze(1).float(), persistent=False)
        self.register_buffer('grd_spatial_shape', torch.tensor([[feat_H, feat_W]]), persistent=False)
        self.register_buffer('level_start_index', torch.tensor([0]), persistent=False)


        self.grd_attention_cross = MultiScaleDeformableAttention(embed_dims=embed_dim, num_heads=8, num_levels=1, num_points=4, batch_first=True)
        self.projector = torch.nn.Linear(embed_dim, 1)

    def forward(self, query, value):
        bs = query.size()[0]
        residual = query
        grd_reference_points = self.grd_reference_points.unsqueeze(0).repeat(bs, 1, 1, 1)
        value_embd = self.grd_attention_cross(query=query, value=value, reference_points=grd_reference_points, spatial_shapes=self.grd_spatial_shape, level_start_index=self.level_start_index)
        return value_embd + residual


class OrientationDecoder(nn.Module):
    def __init__(self, feat_sz, in_chans=256, amp=False):
        super().__init__()
        self.amp = amp
        self.feat_sz = feat_sz

        bn = True
        block_dims = [256, 256, 128, 64]
        add_posEnc = True
        norm_desc = True
        self.ori_embeding = DeepResBlock_desc(bn, last_dim=in_chans, in_channels=in_chans, block_dims=block_dims,
                                              add_posEnc=add_posEnc, norm_desc=norm_desc)

        self.ori_decoder = SwinTransformer(img_size=[self.feat_sz, self.feat_sz], patch_size=5, in_chans=in_chans,
                                           num_classes=2,
                                           embed_dim=48, depths=[1], num_heads=[3],
                                           window_size=9, mlp_ratio=4., qkv_bias=True, qk_scale=None,
                                           drop_rate=0., attn_drop_rate=0., drop_path_rate=0.1,
                                           norm_layer=nn.LayerNorm, ape=False, patch_norm=True,
                                           use_checkpoint=False)

    def forward(self, query_features, reference_features):
        device = query_features.device
        # 自动混合精度上下文
        with autocast(enabled=self.amp):
            _, _, rH, rW = reference_features.shape
            q_cent_feat = F.interpolate(query_features
                , size=(rH, rW), mode='bilinear', align_corners=False)
            diff = q_cent_feat-reference_features
            diff_embd = self.ori_embeding(diff)
            sin_cos = self.ori_decoder(diff_embd)

            return sin_cos

    def forward_center(self, query_features, reference_features):
        device = query_features.device
        # 自动混合精度上下文
        with autocast(enabled=self.amp):
            B, C, qH, qW = query_features.shape
            q_cent_feat = query_features[:, :, qH//2, qW//2].unsqueeze(-1).unsqueeze(-1)
            diff = q_cent_feat-reference_features
            diff_embd = self.ori_embeding(diff)
            sin_cos = self.ori_decoder(diff_embd)

            return sin_cos


class HeadingAwareProjector(nn.Module):
    def __init__(self, feat_dim=1024, desc_dim=128, feat_H=51, feat_W=102):
        super().__init__()
        bn = True
        block_dims = [512, 256, 128, 64]
        add_posEnc = True
        norm_desc = True
        device = 'cuda'

        # cross attention for heading embedding

        self.self_attn1 = img_self_attention(device, feat_H, feat_W, feat_dim)
        self.cross_attn1 = img_cross_attention(device, feat_H, feat_W, feat_dim)
        self.layer_norm11 = nn.LayerNorm(feat_dim)
        self.ffn1 = FFN(feat_dim)
        self.layer_norm12 = nn.LayerNorm(feat_dim)
        self.layer_norm13 = nn.LayerNorm(feat_dim)

        self.self_attn2 = img_self_attention(device, feat_H, feat_W, feat_dim)
        self.cross_attn2 = img_cross_attention(device, feat_H, feat_W, feat_dim)
        self.layer_norm21 = nn.LayerNorm(feat_dim)
        self.ffn2 = FFN(feat_dim)
        self.layer_norm22 = nn.LayerNorm(feat_dim)
        self.layer_norm23 = nn.LayerNorm(feat_dim)

        self.self_attn3 = img_self_attention(device, feat_H, feat_W, feat_dim)
        self.cross_attn3 = img_cross_attention(device, feat_H, feat_W, feat_dim)
        self.layer_norm31 = nn.LayerNorm(feat_dim)
        self.ffn3 = FFN(feat_dim)
        self.layer_norm32 = nn.LayerNorm(feat_dim)
        self.layer_norm33 = nn.LayerNorm(feat_dim)

        self.self_attn4 = img_self_attention(device, feat_H, feat_W, feat_dim)
        self.cross_attn4 = img_cross_attention(device, feat_H, feat_W, feat_dim)
        self.layer_norm41 = nn.LayerNorm(feat_dim)
        self.ffn4 = FFN(feat_dim)
        self.layer_norm42 = nn.LayerNorm(feat_dim)
        self.layer_norm43 = nn.LayerNorm(feat_dim)

        self.self_attn5 = img_self_attention(device, feat_H, feat_W, feat_dim)
        self.cross_attn5 = img_cross_attention(device, feat_H, feat_W, feat_dim)
        self.layer_norm51 = nn.LayerNorm(feat_dim)
        self.ffn5 = FFN(feat_dim)
        self.layer_norm52 = nn.LayerNorm(feat_dim)
        self.layer_norm53 = nn.LayerNorm(feat_dim)

        self.self_attn6 = img_self_attention(device, feat_H, feat_W, feat_dim)
        self.cross_attn6 = img_cross_attention(device, feat_H, feat_W, feat_dim)
        self.layer_norm61 = nn.LayerNorm(feat_dim)
        self.ffn6 = FFN(feat_dim)
        self.layer_norm62 = nn.LayerNorm(feat_dim)
        self.layer_norm63 = nn.LayerNorm(feat_dim)

        self.grd_projector = DeepResBlock_desc(bn, last_dim=desc_dim, in_channels=feat_dim, block_dims=block_dims, add_posEnc=add_posEnc, norm_desc=norm_desc)

    def generate_heading_embedding(self, view_ind, dim=1024, max_freq=64):
        device, dtype, input_dim = view_ind.device, view_ind.dtype, view_ind.shape[-1]
        num_bands = dim // input_dim

        x = view_ind[..., 0]
        y = (view_ind[..., 1]+1)/2
        data = torch.cat([x[..., None], y[..., None]], dim=-1).unsqueeze(-1)

        scales = 2.0 ** torch.linspace(
            0.0, math.log2(max_freq), steps=num_bands, device=device, dtype=dtype
        )
        scales = scales[((None,) * (len(data.shape) - 1))]
        data = data * scales * torch.pi
        data = data.sin().flatten(-2)
        return data

    # grd_feature -> proj grd_feature
    def forward(self, grd_feature, embd_init):
        heading_emd = self.generate_heading_embedding(embd_init) # 生成朝向的初始的坐标编码

        # query: image feature
        # value: heading embedding data
        B, D, H, W = grd_feature.shape
        query = grd_feature
        value = heading_emd.reshape(B, H*W, D)
        query = query.permute(0, 2, 3, 1).reshape(B, H*W, D)

        # iter 1
        query = self.self_attn1(query)
        query = self.layer_norm11(query)

        query = self.cross_attn1(query, value)
        query = self.layer_norm12(query)

        query = self.ffn1(query)
        query = self.layer_norm13(query)


        # iter 2
        query = self.self_attn2(query)
        query = self.layer_norm21(query)

        query = self.cross_attn2(query, value)
        query = self.layer_norm22(query)

        query = self.ffn2(query)
        query = self.layer_norm23(query)

        # iter 3
        query = self.self_attn3(query)
        query = self.layer_norm31(query)

        query = self.cross_attn3(query, value)
        query = self.layer_norm32(query)

        query = self.ffn3(query)
        query = self.layer_norm33(query)

        # iter 4
        query = self.self_attn4(query)
        query = self.layer_norm41(query)

        query = self.cross_attn4(query, value)
        query = self.layer_norm42(query)

        query = self.ffn4(query)
        query = self.layer_norm43(query)

        # iter 5
        query = self.self_attn5(query)
        query = self.layer_norm51(query)

        query = self.cross_attn5(query, value)
        query = self.layer_norm52(query)

        query = self.ffn5(query)
        query = self.layer_norm53(query)

        # iter 6
        query = self.self_attn6(query)
        query = self.layer_norm61(query)

        query = self.cross_attn6(query, value)
        query = self.layer_norm62(query)

        query = self.ffn6(query)
        query = self.layer_norm63(query)

        query = query.permute(0, 2, 1).view(B, D, H, W)
        grd_desc = self.grd_projector(query).flatten(2)  # [bs,c,h*w]
        return grd_desc


class SatProjector(nn.Module):
    def __init__(self, feat_dim=1024, bev_size=41, desc_dim=128):
        super().__init__()
        bn = True
        block_dims = [512, 256, 256, 128]
        add_posEnc = True
        norm_desc = True
        self.bev_size = bev_size
        self.sat_projector = DeepResBlock_desc(bn, last_dim=desc_dim, in_channels=feat_dim, block_dims=block_dims, add_posEnc=add_posEnc, norm_desc=norm_desc)

    def forward(self, feat_map):
        # feat_map = nn.functional.interpolate(feat_map, (self.bev_size, self.bev_size), mode='bilinear')
        sat_desc = self.sat_projector(feat_map).flatten(2)
        return sat_desc

