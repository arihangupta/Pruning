"""Epoch checkpoints: a run that is cut off and continued must equal one that was never interrupted (real training on the CPU)."""
import pytest
import torch
import torch.nn as nn

from shared import config, energy, resume


class Boom(Exception):
    pass


def train(ckpt, stop_after=None, epochs=6, patience=None, aucs=None):
    torch.manual_seed(1)
    x, y = torch.randn(64, 10), torch.randint(0, 3, (64,))
    model = nn.Sequential(nn.Linear(10, 16), nn.ReLU(), nn.Dropout(0.3), nn.Linear(16, 3))        # dropout: needs the RNG state
    opt = torch.optim.AdamW(model.parameters(), lr=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 6)
    g = torch.Generator().manual_seed(3)
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x, y), batch_size=16, shuffle=True, generator=g)
    ledger, log, ran = energy.CompressionLedger("t"), [], []

    def epoch(ep):
        if stop_after is not None and ep == stop_after:
            raise Boom
        ran.append(ep)
        model.train()
        for a, b in loader:
            opt.zero_grad()
            nn.functional.cross_entropy(model(a), b).backward()
            opt.step()
        sched.step()

    def val(ep):
        model.eval()
        with torch.no_grad():
            return {config.SELECTION_METRIC: aucs[ep] if aucs else -float(nn.functional.cross_entropy(model(x), y))}
    model, best = resume.train_epochs(model, epochs=epochs, epoch_fn=epoch, val_fn=val, opt=opt, sched=sched, ledger=ledger, selection=None, tag="ft", log=log,
                                      loader=loader, ckpt=ckpt, patience=patience)
    return {k: v.clone() for k, v in model.state_dict().items()}, best, log, ran, ledger


@pytest.fixture(autouse=True)
def roots(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "MODELS_ROOT", tmp_path / "models")
    energy.init_session(idle_seconds=0)


def test_interrupted_equals_uninterrupted():
    full = train(resume.Checkpoint("d", "a", {"lr": 1}))
    with pytest.raises(Boom):
        train(resume.Checkpoint("d", "b", {"lr": 1}), stop_after=3)
    c = resume.Checkpoint("d", "b", {"lr": 1})
    res = train(c)
    assert res[3] == [3, 4, 5]                                   # epochs 0-2 were not repeated
    assert all(torch.equal(full[0][k], res[0][k]) for k in full[0])
    assert full[1] == res[1] and [r["epoch"] for r in res[2]] == list(range(6))
    assert len(res[4].steps) == 6                                # energy of the earlier epochs is kept
    assert c.resumed_at == ["ft:ep3"]
    assert train(resume.Checkpoint("d", "b", {"lr": 1}))[3] == []        # a finished phase is not repeated


def test_early_stop_counter_survives():
    aucs = [0.5, 0.9, 0.8, 0.7, 0.6, 0.95]
    with pytest.raises(Boom):
        train(resume.Checkpoint("d", "e", {}), stop_after=3, patience=3, aucs=aucs)
    r = train(resume.Checkpoint("d", "e", {}), patience=3, aucs=aucs)
    assert r[3] == [3, 4] and r[1] == 1                          # stops at epoch 4, never reaches 0.95


def test_changed_settings_do_not_reuse_and_do_not_delete(tmp_path):
    with pytest.raises(Boom):
        train(resume.Checkpoint("d", "s", {"lr": 1}), stop_after=2)
    with pytest.warns(UserWarning, match="settings changed"):
        assert resume.Checkpoint("d", "s", {"lr": 2}).load("ft") is None
    assert list((tmp_path / "models" / "d" / "_trainstate" / "resume").glob("s.stale-*"))


def test_damaged_checkpoint_starts_over(tmp_path):
    with pytest.raises(Boom):
        train(resume.Checkpoint("d", "x", {}), stop_after=2)
    p = tmp_path / "models" / "d" / "_trainstate" / "resume" / "x" / "ft.pt"
    p.write_bytes(p.read_bytes()[:100])
    with pytest.warns(UserWarning, match="unreadable"):
        assert train(resume.Checkpoint("d", "x", {}))[3] == list(range(6))
