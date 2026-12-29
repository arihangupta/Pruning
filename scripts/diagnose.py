"""Where do the TensorRT engines lose accuracy? Reads the finished models; its own engines go to a temporary folder."""
import tempfile
from pathlib import Path

import torch

import engine
import models
from config import ROOT
from data import DEV
from run import load
from train import auc_acc, predict

TMP = Path(tempfile.mkdtemp())


def show(label, make, ds):
    try:
        auc, acc = auc_acc(*predict(make(), ds, "test"))
        print(f"  {label:42s} AUC {auc:.4f}  accuracy {acc:.4f}", flush=True)
    except Exception as e:
        print(f"  {label:42s} {type(e).__name__}: {str(e)[:150]}", flush=True)
    torch.cuda.empty_cache()


def fresh(net, ds, precision):
    (TMP / "e").write_bytes(engine.build(net, ds, precision))
    return engine.Engine(TMP / "e")


def finished(ds, name, precision):
    return engine.Engine(ROOT / "models" / ds / name / f"{precision}.engine")


def amp(net):
    def f(x):
        with torch.autocast(DEV, torch.float16):
            return net(x)
    return f


def plain(self, x, attn_mask=None):
    """The same attention, written out as matrix products."""
    n, tokens, _ = x.shape
    q, k, v = self.qkv(x).reshape(n, tokens, 3, self.heads, 64).permute(2, 0, 3, 1, 4).unbind(0)
    a = (q @ k.transpose(-2, -1) / 8).softmax(-1)
    return self.proj((a @ v).transpose(1, 2).reshape(n, tokens, 64 * self.heads))


print("1. Same weights, PyTorch against the finished fp32 engine (test set)")
for ds in ("bloodmnist", "dermamnist"):
    for name in ("resnet50", "resnet50-prune0.5", "vit_tiny", "vit_tiny-ft", "vit_tiny-prune0.25", "vit_small",
                 "vit_small-prune0.25", "vit_tiny-kd-vit_small", "vit_base"):
        print(ds, name, flush=True)
        show("PyTorch fp32", lambda: load(ds, name), ds)
        show("finished engine fp32", lambda: finished(ds, name, "fp32"), ds)

print("\n2. bloodmnist vit_tiny, different ways to run it")
ds, net = "bloodmnist", load("bloodmnist", "vit_tiny")
show("PyTorch fp16", lambda: amp(net), ds)
show("new engine fp32, same code", lambda: fresh(net, ds, "fp32"), ds)
models.Attention.forward = plain
show("PyTorch fp32, attention written out", lambda: net, ds)
show("new engine fp32, attention written out", lambda: fresh(net, ds, "fp32"), ds)
show("new engine fp16, attention written out", lambda: fresh(net, ds, "fp16"), ds)

print("\n3. dermamnist resnet50 int8: is it the calibration or TensorRT?")
ds, net = "dermamnist", load("dermamnist", "resnet50")
show("PyTorch with the int8 rounding", lambda: engine.quantize(net, ds), ds)
show("finished engine int8", lambda: finished(ds, "resnet50", "int8"), ds)
