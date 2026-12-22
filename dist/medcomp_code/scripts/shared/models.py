"""Architecture builders shared by training, compression, loading and benchmarking.

An architecture is fully described by a JSON-serializable `arch` dict that is
stored in every artifact's meta.json, so any artifact can be rebuilt without
guessing from file names:

    {"family": "resnet",     "num_classes": 8, "stage_planes": [64,128,256,512]}
    {"family": "timm_vit",   "num_classes": 8, "timm_name": "vit_small_patch16_224"}
    {"family": "deploy_vit", "num_classes": 8, "embed_dim": 384, "head_dim": 64, "depth": 12,
                             "per_layer_num_heads": [...], "per_layer_mlp_dim": [...],
                             "final_norm_eps": 1e-5}
"""
from __future__ import annotations

import re
from functools import partial
from typing import List, Optional

import torch
import torch.nn as nn
from torchvision.models.resnet import Bottleneck

from . import config


def resolve_vit_arch(name: str) -> str:
    """'tiny' / 'vit_tiny' / 'vit_tiny_patch16_224' -> the timm name listed in config.VIT_ARCHS."""
    for full in config.VIT_ARCHS:
        if name in (full, full.replace("_patch16_224", ""), full.replace("_patch16_224", "").replace("vit_", "")):
            return full
    raise ValueError(f"unknown ViT arch {name!r}; choose from {config.VIT_ARCHS} (or tiny/small/base)")


def timm_version() -> str:
    import timm
    return getattr(timm, "__version__", "?")


def create_timm_pretrained(name: str, pretrained: bool, num_classes: int, **kw):
    """timm.create_model with the pinned pretrained tag (config.VIT_PRETRAINED_TAG).
    Returns (model, provenance dict for meta.json). timm < 0.9 has no tags: it loads its default
    checkpoint, which for tiny/small/base is the same augreg_in21k_ft_in1k weights."""
    import timm
    if config.TINY_MODELS:
        return tiny_vit(name, num_classes, **kw), {"timm_version": timm_version(), "pretrained_name": None, "pretrained_tag": "TINY TEST MODEL"}
    tag = config.VIT_PRETRAINED_TAG if pretrained else None
    full = name
    major_minor = tuple(int(x) for x in re.findall(r"\d+", timm_version())[:2] or (0, 0))
    if tag and major_minor >= (0, 9) and "." not in name:
        full = f"{name}.{tag}"
    model = timm.create_model(full, pretrained=pretrained, num_classes=num_classes, **kw)
    cfg = getattr(model, "pretrained_cfg", None) or getattr(model, "default_cfg", None) or {}
    used = cfg.get("tag") or (cfg.get("hf_hub_id") or cfg.get("url") or "timm-default") if pretrained else None
    return model, {"timm_version": timm_version(), "pretrained_name": full if pretrained else None,
                   "pretrained_tag": used}

def tiny_vit(name: str, num_classes: int, **kw):
    """MEDCOMP_TINY=1: same widths, 2 blocks, random weights (pipeline tests only)."""
    import timm
    return timm.create_model(name.split(".")[0], pretrained=False, num_classes=num_classes, depth=2, **kw)


RESNET50_PLANES = [16, 32, 64, 128] if config.TINY_MODELS else [64, 128, 256, 512]
RESNET50_LAYERS = [1, 1, 1, 1] if config.TINY_MODELS else [3, 4, 6, 3]


# ---------------------------------------------------------------------------
# ResNet-50 with configurable per-stage bottleneck width
# ---------------------------------------------------------------------------
class CustomResNet(nn.Module):
    """torchvision-compatible ResNet-50 whose bottleneck widths ("planes") are per stage.

    With stage_planes=[64,128,256,512] the state_dict keys and shapes are identical
    to torchvision.models.resnet50, so ImageNet / baseline weights load directly.

    Channel structure used by structured pruning (see CNN_pruning.py): in a
    Bottleneck, conv1/conv2 have `planes` output channels and conv3 expands to
    `planes * 4` (Bottleneck.expansion). Pruning keeps a subset P of internal
    channels and, for the expanded/residual stream, the group of 4 channels
    {4p, 4p+1, 4p+2, 4p+3} for every kept p in P. Every block in the stage shares
    the same residual stream, so the same P is applied to all blocks in a stage.
    """

    def __init__(self, stage_planes: Optional[List[int]] = None, num_classes: int = 1000,
                 layers: Optional[List[int]] = None, random_init: bool = False):
        super().__init__()
        stage_planes = list(stage_planes or RESNET50_PLANES)
        layers = list(layers or RESNET50_LAYERS)
        block = Bottleneck
        self.inplanes = 64
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.stage_planes = stage_planes
        self.layers_cfg = layers
        self.layer1 = self._make_layer(block, stage_planes[0], layers[0])
        self.layer2 = self._make_layer(block, stage_planes[1], layers[1], stride=2)
        self.layer3 = self._make_layer(block, stage_planes[2], layers[2], stride=2)
        self.layer4 = self._make_layer(block, stage_planes[3], layers[3], stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(stage_planes[3] * block.expansion, num_classes)
        if random_init:
            self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.constant_(m.weight, 1)
            nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, 0, 0.01)
            nn.init.constant_(m.bias, 0)

    def _make_layer(self, block, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes * block.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * block.expansion),
            )
        mods = [block(self.inplanes, planes, stride=stride, downsample=downsample)]
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            mods.append(block(self.inplanes, planes))
        return nn.Sequential(*mods)

    def forward(self, x):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        x = torch.flatten(self.avgpool(x), 1)
        return self.fc(x)


def resnet50_imagenet(num_classes: int) -> CustomResNet:
    """ResNet-50 initialized from torchvision ImageNet weights with a new head."""
    if config.TINY_MODELS:
        return CustomResNet(RESNET50_PLANES, num_classes=num_classes, random_init=True)
    from torchvision import models
    tv = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
    m = CustomResNet(RESNET50_PLANES, num_classes=1000)
    m.load_state_dict(tv.state_dict())
    m.fc = nn.Linear(m.fc.in_features, num_classes)
    return m


def infer_stage_planes(state_dict) -> List[int]:
    return [int(state_dict[f"layer{i}.0.conv1.weight"].shape[0]) for i in range(1, 5)]


def _timm_layers():
    """timm>=0.9 exposes timm.layers; older versions only timm.models.layers."""
    try:
        import timm.layers as L
    except ImportError:  # pragma: no cover
        import timm.models.layers as L
    return L


# ---------------------------------------------------------------------------
# Deployment ViT (physically smaller after structured pruning)
# ---------------------------------------------------------------------------
class DeployMlp(nn.Module):
    def __init__(self, in_features, hidden_features, out_features=None, act_layer=nn.GELU, drop=0.0):
        super().__init__()
        out_features = out_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        return self.drop(self.fc2(self.drop(self.act(self.fc1(x)))))


class DeployAttention(nn.Module):
    def __init__(self, dim, num_heads, head_dim, qkv_bias=True, attn_drop=0.0, proj_drop=0.0):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scale = head_dim ** -0.5
        self.inner_dim = head_dim * num_heads
        self.qkv = nn.Linear(dim, self.inner_dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(self.inner_dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B, N, _ = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = self.attn_drop(((q @ k.transpose(-2, -1)) * self.scale).softmax(dim=-1))
        x = (attn @ v).transpose(1, 2).reshape(B, N, self.inner_dim)
        return self.proj_drop(self.proj(x))


class DeployBlock(nn.Module):
    def __init__(self, dim, num_heads, head_dim, mlp_hidden_dim, qkv_bias=True, drop=0.0,
                 attn_drop=0.0, drop_path=0.0, norm_layer=nn.LayerNorm):
        super().__init__()
        DropPath = _timm_layers().DropPath
        self.norm1 = norm_layer(dim)
        self.attn = DeployAttention(dim, num_heads, head_dim, qkv_bias=qkv_bias,
                                    attn_drop=attn_drop, proj_drop=drop)
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = norm_layer(dim)
        self.mlp = DeployMlp(dim, mlp_hidden_dim, drop=drop)

    def forward(self, x):
        x = x + self.drop_path(self.attn(self.norm1(x)))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class DeployVisionTransformer(nn.Module):
    """ViT whose per-layer head count and MLP width (and global embed dim) can be pruned.

    Matches the module/parameter names of timm VisionTransformer (token pooling, no fc_norm),
    so unpruned weights map 1:1. `final_norm_eps` defaults to 1e-5 because the legacy pruning
    code built the final LayerNorm with PyTorch's default eps (timm uses 1e-6); keeping it makes
    previously trained one-shot checkpoints reproduce exactly.
    """

    def __init__(self, img_size=224, patch_size=16, in_chans=3, num_classes=1000, embed_dim=192,
                 depth=12, head_dim=64, per_layer_num_heads=None, per_layer_mlp_dim=None,
                 qkv_bias=True, drop_rate=0.0, attn_drop_rate=0.0, drop_path_rate=0.0,
                 final_norm_eps=1e-5):
        super().__init__()
        L = _timm_layers()
        PatchEmbed, trunc_normal_ = L.PatchEmbed, L.trunc_normal_
        self.num_classes = num_classes
        self.embed_dim = embed_dim
        self.img_size = img_size
        self.patch_size = patch_size
        self.depth = depth
        self.head_dim = head_dim
        self.patch_embed = PatchEmbed(img_size=img_size, patch_size=patch_size, in_chans=in_chans,
                                      embed_dim=embed_dim)
        num_patches = self.patch_embed.num_patches
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.pos_drop = nn.Dropout(p=drop_rate)
        per_layer_num_heads = list(per_layer_num_heads or [embed_dim // head_dim] * depth)
        per_layer_mlp_dim = list(per_layer_mlp_dim or [embed_dim * 4] * depth)
        self.per_layer_num_heads = per_layer_num_heads
        self.per_layer_mlp_dim = per_layer_mlp_dim
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        self.blocks = nn.ModuleList([
            DeployBlock(embed_dim, per_layer_num_heads[i], head_dim, per_layer_mlp_dim[i],
                        qkv_bias=qkv_bias, drop=drop_rate, attn_drop=attn_drop_rate, drop_path=dpr[i],
                        norm_layer=partial(nn.LayerNorm, eps=1e-6))
            for i in range(depth)])
        self.norm = nn.LayerNorm(embed_dim, eps=final_norm_eps)
        self.head = nn.Linear(embed_dim, num_classes) if num_classes > 0 else nn.Identity()
        trunc_normal_(self.pos_embed, std=0.02)
        trunc_normal_(self.cls_token, std=0.02)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        trunc_normal_ = _timm_layers().trunc_normal_
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward_features(self, x):
        B = x.shape[0]
        x = self.patch_embed(x)
        x = torch.cat((self.cls_token.expand(B, -1, -1), x), dim=1)
        x = self.pos_drop(x + self.pos_embed)
        for blk in self.blocks:
            x = blk(x)
        return self.norm(x)[:, 0]

    def forward(self, x):
        return self.head(self.forward_features(x))


# ---------------------------------------------------------------------------
# Generic builder from an `arch` dict
# ---------------------------------------------------------------------------
def build(arch: dict) -> nn.Module:
    fam = arch["family"]
    nc = int(arch["num_classes"])
    if fam == "resnet":
        return CustomResNet(arch.get("stage_planes", RESNET50_PLANES), num_classes=nc)
    if fam == "timm_vit":
        import timm
        if config.TINY_MODELS:
            return tiny_vit(arch["timm_name"], nc)
        return timm.create_model(arch["timm_name"], pretrained=False, num_classes=nc)
    if fam == "deploy_vit":
        return DeployVisionTransformer(
            img_size=config.IMG_SIZE, patch_size=arch.get("patch_size", 16), num_classes=nc,
            embed_dim=arch["embed_dim"], depth=arch["depth"], head_dim=arch["head_dim"],
            per_layer_num_heads=arch["per_layer_num_heads"], per_layer_mlp_dim=arch["per_layer_mlp_dim"],
            final_norm_eps=arch.get("final_norm_eps", 1e-5))
    raise ValueError(f"Unknown architecture family {fam!r}")


def arch_resnet(num_classes: int, stage_planes=None) -> dict:
    return {"family": "resnet", "num_classes": int(num_classes),
            "stage_planes": [int(p) for p in (stage_planes or RESNET50_PLANES)]}


def arch_timm_vit(timm_name: str, num_classes: int) -> dict:
    return {"family": "timm_vit", "num_classes": int(num_classes), "timm_name": timm_name}


def arch_deploy_vit(num_classes: int, embed_dim: int, head_dim: int, depth: int,
                    per_layer_num_heads, per_layer_mlp_dim, final_norm_eps=1e-5) -> dict:
    return {"family": "deploy_vit", "num_classes": int(num_classes), "embed_dim": int(embed_dim),
            "head_dim": int(head_dim), "depth": int(depth),
            "per_layer_num_heads": [int(h) for h in per_layer_num_heads],
            "per_layer_mlp_dim": [int(d) for d in per_layer_mlp_dim],
            "final_norm_eps": float(final_norm_eps)}


def arch_family_short(arch: dict) -> str:
    """Short source-architecture tag used in model identifiers."""
    if arch["family"] == "resnet":
        return "resnet50" if list(arch.get("stage_planes", RESNET50_PLANES)) == RESNET50_PLANES else "resnet50pruned"
    if arch["family"] == "timm_vit":
        return arch["timm_name"].replace("_patch16_224", "")
    return "vitdeploy"
