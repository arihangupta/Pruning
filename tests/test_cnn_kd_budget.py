"""ResNet KD has the ViT KD training budget; the extra-training control matches it; the legacy mode is unchanged."""
import pytest
import torch
import torch.nn as nn

import CNN_pruning as C
from shared import config


@pytest.fixture
def net():
    return nn.Linear(4, 2)


def test_same_budget_as_vit():
    keys = ("epochs", "min_lr", "weight_decay", "warmup_epochs", "early_stop_patience")
    assert {k: config.CNN_KD[k] for k in keys} == {k: config.VIT_KD[k] for k in keys}
    assert C.extra_ft_epochs() == config.CNN_KD["epochs"] + config.CNN_PRUNE["finetune_epochs"]


def test_schedule_warms_up_and_decays(net, monkeypatch):
    monkeypatch.setattr(C, "MAX_BATCHES", None)
    opt, sched, patience = C.long_training(net, 50, 3e-4, range(10))
    assert isinstance(opt, torch.optim.AdamW) and patience == 10
    lrs = []
    for _ in range(500):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()
    assert lrs[0] == pytest.approx(1e-5) and max(lrs) == pytest.approx(3e-4) and lrs.index(max(lrs)) == 29
    assert opt.param_groups[0]["lr"] == pytest.approx(1e-6)


def test_legacy_mode_keeps_two_constant_epochs(net, monkeypatch):
    monkeypatch.setattr(C, "KD_SETTINGS", {**C.KD_SETTINGS, "settings": "legacy"})
    opt, sched, patience = C.long_training(net, 2, 3e-4, range(10))
    assert C.kd_cfg()["epochs"] == 2 and type(opt) is torch.optim.Adam and sched is None and patience is None


def test_plain_pruning_has_the_vit_recovery_budget(net, monkeypatch):
    monkeypatch.setattr(C, "MAX_BATCHES", None)
    c, v = config.CNN_PRUNE, config.VIT_ONESHOT
    assert (c["recovery_epochs"], c["recovery_lr"], c["recovery_min_lr"], c["recovery_weight_decay"]) == \
        (v["recovery_epochs"], v["recovery_lr"], v["min_lr"], v["weight_decay"])
    epochs, lr, opt, sched = C.recovery_training(net, range(7))
    assert epochs == 10 and isinstance(opt, torch.optim.AdamW)
    for _ in range(70):
        opt.step()
        sched.step()
    assert opt.param_groups[0]["lr"] == pytest.approx(1e-6)
    assert C.extra_ft_epochs() == 52                      # the KD budget and its control are unchanged


def test_legacy_pruning_keeps_two_epochs(net, monkeypatch):
    monkeypatch.setattr(C, "KD_SETTINGS", {**C.KD_SETTINGS, "settings": "legacy"})
    epochs, _, opt, sched = C.recovery_training(net, range(7))
    assert epochs == 2 and type(opt) is torch.optim.Adam and sched is None
