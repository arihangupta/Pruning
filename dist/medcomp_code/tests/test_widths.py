"""Hardware-friendly pruning: widths, forward passes, int4 divisibility at 0.3 / 0.5 / 0.7, on the FULL-SIZE architectures."""
import pytest
import torch
import torch.nn as nn

import CNN_pruning as C
import ViT_pruning as V
from shared import config, energy, models
from shared.rounding import pruned_width, round_width

RATIOS = [0.3, 0.5, 0.7]


@pytest.mark.parametrize("kept,orig,mult,want", [(45, 64, 8, 48), (44, 64, 8, 48), (43.9, 64, 8, 40), (3, 64, 8, 8), (0, 64, 8, 8), (63, 64, 8, 64), (500, 100, 32, 96), (5, 6, 8, 6)])
def test_round_width(kept, orig, mult, want):
    assert round_width(kept, orig, mult) == want


def test_round_width_properties():
    for orig in (32, 64, 192, 384, 768, 1536, 3072):
        for kept in range(0, orig + 1, 7):
            w = round_width(kept, orig, 32)
            assert w % 32 == 0 and 32 <= w <= orig and (abs(w - kept) <= 16 or w in (32, orig))


@pytest.mark.parametrize("ratio", RATIOS)
def test_resnet_pruning_and_student_have_the_same_rounded_widths(ratio, monkeypatch):
    monkeypatch.setattr(C, "DEVICE", torch.device("cpu"))
    base = models.build(models.arch_resnet(8)).eval()
    planes = C.target_planes(base.stage_planes, ratio)
    assert all(p % 8 == 0 and p >= 8 for p in planes)
    assert planes == [pruned_width(p, ratio, 8) for p in (64, 128, 256, 512)]
    energy.init_session(idle_seconds=0)
    student, _ = C.make_student(base, "bloodmnist", ratio, energy.CompressionLedger("t"))      # KD student (real code path)
    assert list(student.stage_planes) == planes
    keep = {s: C.l1_stage_keep(base, s, k) for s, k in zip(C.STAGES, planes)}
    pruned = C.build_pruned_copy(base, keep, 8).eval()                                       # pruned network (real code path)
    assert list(pruned.stage_planes) == planes
    x = torch.randn(2, 3, 224, 224)
    with torch.inference_mode():
        for m in (student.eval(), pruned):
            y = m(x)
            assert y.shape == (2, 8) and torch.isfinite(y).all()
    a = C.achieved(base.stage_planes, planes, ratio)
    assert abs(a["achieved_unit_ratio"] - ratio) < 0.03


@pytest.mark.parametrize("ratio", RATIOS)
@pytest.mark.parametrize("arch", ["vit_tiny_patch16_224", "vit_small_patch16_224", "vit_base_patch16_224"])
def test_vit_pruning(arch, ratio):
    torch.manual_seed(0)
    base = models.build(models.arch_timm_vit(arch, 8))
    g = V.gated_from_baseline(arch, 8, base.state_dict()).eval()
    groups = V.gate_modules(g)
    scores = {k: [torch.rand_like(m.weight) * (1 + i) for i, m in enumerate(ms)] for k, ms in groups.items()}    # uneven layers
    info = V.prune_gates(groups, scores, ratio)
    for k, ms in groups.items():                    # each layer keeps exactly its highest-scoring units
        for m, s, c in zip(ms, scores[k], info[k]["kept_per_layer"]):
            kept = m.weight.flatten() == 1
            assert int(kept.sum()) == c
            assert s.flatten()[kept].min() >= (s.flatten()[~kept].max() if (~kept).any() else 0)
    d, a = V.to_deploy(g, 8)
    assert a["embed_dim"] % 32 == 0 and a["embed_dim"] >= 32
    assert all(x % 32 == 0 and x >= 32 for x in a["per_layer_mlp_dim"])
    assert all(1 <= h <= g.num_heads for h in a["per_layer_num_heads"])
    lin = {n: m.in_features for n, m in d.named_modules() if isinstance(m, nn.Linear)}
    assert len(lin) == 4 * a["depth"] + 1
    assert not {n: f for n, f in lin.items() if f % config.TORCHAO["int4_group_size"]}         # int4 can take every layer
    with torch.inference_mode():
        y = d.eval()(torch.randn(2, 3, 224, 224))
    assert y.shape == (2, 8) and torch.isfinite(y).all()
    assert abs(V.achieved(info)["achieved_unit_ratio"] - ratio) < 0.12


def test_every_layer_keeps_a_head_even_if_ranked_last():
    flat = torch.cat([torch.full((3,), 0.01), torch.rand(33) + 1])
    raw, counts = V.layer_keep_counts(flat, [3] * 12, 0.5, None)
    assert raw[0] == 0 and counts[0] == 1
