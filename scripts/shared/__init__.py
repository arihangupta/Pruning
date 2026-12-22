"""Shared modules for the medical-image compression benchmark.

Every pipeline script imports from here so that paths, data handling, metrics,
precision/backends, energy measurement and statistics are implemented once.

    config    - all paths, seeds, dataset list, hyperparameters, feature flags
    data      - reproducible dataset loading, cached uint8 test tensors, calibration sets
    metrics   - the ONLY place accuracy/AUC/F1 are computed
    models    - architecture builders (ResNet-50 / pruned ResNet, timm ViT, pruned "deploy" ViT)
    artifacts - model artifact folders (meta.json + weights/engine), size/params/FLOPs
    backends  - uniform load()/build interface for torch_eager, tensorrt, torch_cpu, torchao_gpu
    energy    - NVML/RAPL/CodeCarbon energy windows with telemetry
    stats     - descriptive stats, Welch + Holm, paired bootstrap, DeLong
"""
