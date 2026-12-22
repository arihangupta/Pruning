#!/usr/bin/env python3
"""Download the ImageNet weights once (torchvision ResNet-50, timm ViTs) into TORCH_HOME / HF_HOME, so training
jobs do not depend on the network later. run_all.py points both folders into MEDCOMP_ROOT.

    python fetch_pretrained.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared import config, models  # noqa: E402

if __name__ == "__main__":
    print("resnet50:", sum(p.numel() for p in models.resnet50_imagenet(8).parameters()), "parameters", flush=True)
    for a in config.VIT_ARCHS:
        m, prov = models.create_timm_pretrained(a, True, 8)
        print(f"{a}:", sum(p.numel() for p in m.parameters()), "parameters", prov, flush=True)
