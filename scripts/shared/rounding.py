"""One rounding rule for every pruned width (ViT embedding / MLP widths, ResNet stage widths, KD students).

round_width(kept, original, multiple): the nearest multiple of `multiple` (ties go up), at least one
multiple, never above the original width. If the original itself is smaller than one multiple there is
nothing to round to and the original width is returned. If the original is not a multiple, the largest
allowed result is the largest multiple below it.
"""
from __future__ import annotations

import math


def round_width(kept: float, original: int, multiple: int) -> int:
    original, multiple = int(original), int(multiple)
    if original <= 0 or multiple <= 0:
        raise ValueError(f"original ({original}) and multiple ({multiple}) must be positive")
    if original < multiple:
        return original
    # the 1e-9 keeps 0.7 * 640 = 447.99999999999994 on the correct side of a tie
    r = int(math.floor(float(kept) / multiple + 0.5 + 1e-9)) * multiple
    return max(multiple, min(r, (original // multiple) * multiple))


def pruned_width(original: int, ratio: float, multiple: int) -> int:
    """Width kept when a fraction `ratio` of `original` units is pruned."""
    if not 0.0 <= ratio < 1.0:
        raise ValueError(f"prune ratio must be in [0, 1), got {ratio}")
    return round_width(original * (1.0 - ratio), original, multiple)
