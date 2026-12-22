#!/usr/bin/env python3
"""Build reduced-precision variants (fp16/bf16 eager, TensorRT fp32/fp16/int8, torch_cpu fp32/int8, 
torchao fp32/int8/int4 for ViTs, simulated int4 for ResNet-50) for existing fp32 source models. The compression pipelines call the same code
(shared/quantize.py) automatically; run this on the benchmarking machine to (re)build TensorRT engines,
which are specific to the GPU architecture.

    python quantize.py [--datasets ...] [--family cnn|vit|all] [--models <ids>] [--variants int8:tensorrt ...] [--no_eval] [--strict] [--dry_run]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

if __name__ == "__main__":
    from shared import quantize
    quantize.main()
