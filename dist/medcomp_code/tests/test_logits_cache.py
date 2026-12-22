"""Stored test logits: used when nothing changed, never when the artifact did."""

import numpy as np
import pytest

from shared import backends, config, data


@pytest.fixture
def art(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RESULTS_ROOT", tmp_path / "r")
    monkeypatch.setattr(config, "CACHE_ROOT", tmp_path / "c", raising=False)
    calls = []

    class Fake:
        model_id, device, training = "m", "cpu", False
        meta = {"dataset": "bloodmnist", "created": "t1"}

        def __call__(self, x):
            import torch
            calls.append(len(x))
            return torch.randn(len(x), 8)
    fake = Fake()
    monkeypatch.setattr(backends, "load", lambda *a, **k: fake)

    def batches(*a, **k):
        import torch
        for _ in range(2):
            yield torch.zeros(16, 3, 8, 8), torch.arange(16) % 8
    monkeypatch.setattr(data, "iter_cached", batches)
    return tmp_path, fake, calls


def test_second_evaluation_reuses_logits_and_new_artifact_does_not(art):
    d, fake, calls = art
    a, _ = backends.evaluate_artifact(d)
    b, _ = backends.evaluate_artifact(d)
    assert len(calls) == 2 and np.array_equal(a.logits, b.logits) and a.metrics == b.metrics
    fake.meta = {**fake.meta, "created": "t2"}               # rebuilt
    backends.evaluate_artifact(d)
    assert len(calls) == 4
    backends.evaluate_artifact(d, max_batches=1)             # a dry run never stands in for a full test set
    assert len(calls) == 6


def test_fixed_inference_code_is_not_answered_from_old_logits(art, monkeypatch):
    d, _, calls = art
    backends.evaluate_artifact(d)
    monkeypatch.setattr(backends, "_inference_code_sha", lambda: "after a fix")
    backends.evaluate_artifact(d)
    assert len(calls) == 4


def test_validation_split_and_other_precisions_are_not_cached(art):
    d, _, calls = art
    backends.evaluate_artifact(d, "val")
    backends.evaluate_artifact(d, precision="amp_fp16")
    assert not (d / "test_logits.npz").exists() and len(calls) == 4


def test_damaged_file_is_ignored(art):
    d, _, calls = art
    (d / "test_logits.npz").write_bytes(b"x")
    with pytest.warns(UserWarning, match="evaluating again"):
        backends.evaluate_artifact(d)
    assert len(calls) == 2
