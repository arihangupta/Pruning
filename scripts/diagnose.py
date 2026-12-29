"""Why do some ResNets collapse in int8? Compares calibration methods in PyTorch on up to 2048 test images. Changes nothing."""
import numpy as np
import torch
import torch.nn.functional as F

import engine
from data import batches
from run import load
from train import auc_acc

seen = {}  # layer: [(largest value, sample of values) per calibration batch]


def forward(self, x):
    if self.training:  # calibration
        v = x.abs().flatten()
        seen.setdefault(self, []).append((v.max().item(), v[::max(1, len(v) // 100000)].cpu()))
        return self.layer(x)
    k, w = self.layer, self.layer.weight
    if "a" in self.mode:
        x = torch.fake_quantize_per_tensor_affine(x, self.peak / 127, 0, -128, 127)
    if "w" in self.mode:
        w = torch.fake_quantize_per_channel_affine(w, self.scale, self.zero, 0, -128, 127)
    return F.linear(x, w, k.bias) if isinstance(k, torch.nn.Linear) else F.conv2d(x, w, k.bias, k.stride, k.padding)


def largest(s):
    return max(m for m, _ in s)


def quantile(p):
    return lambda s: float(np.mean([np.quantile(v.numpy(), p) for _, v in s]))


def least_squares(s):
    v, top = torch.cat([v for _, v in s]), largest(s)
    return min((top * f for f in np.linspace(0.02, 1, 50)),
               key=lambda p: ((v / (p / 127)).round().clamp(max=127) * (p / 127) - v).pow(2).mean().item())


RANGES = {"largest value (now)": largest, "mean of batch maxima": lambda s: float(np.mean([m for m, _ in s])),
          "quantile 0.99999": quantile(.99999), "quantile 0.9999": quantile(.9999), "quantile 0.999": quantile(.999),
          "least squares": least_squares}
engine.Quantized.forward = forward

for ds, name in [("dermamnist", "resnet50"), ("dermamnist", "resnet50-prune0.25"), ("pathmnist", "resnet50"), ("bloodmnist", "resnet50")]:
    print(f"\n{ds} {name}", flush=True)
    seen.clear()
    net = load(ds, name)
    q = engine.quantize(net, ds)
    layers = {n: m for n, m in q.named_modules() if isinstance(m, engine.Quantized)}
    test = [b for _, b in zip(range(16), batches(ds, "test", 128, epoch=0))]

    def show(label, model, part=test):
        with torch.inference_mode():
            z, y = (torch.cat(v).cpu().numpy() for v in zip(*[(model(x), y) for x, y in part]))
        auc, acc = auc_acc(z, y)
        print(f"  {label:34s} AUC {auc:.4f}  accuracy {acc:.4f}", flush=True)

    def use(mode, method=largest):
        for m in layers.values():
            m.mode, m.peak = mode, max(method(seen[m]), 1e-8)
    show("fp32", net)
    use("w")
    show("int8 weights only", q)
    use("a")
    show("int8 activations only", q)
    for label, method in RANGES.items():
        use("aw", method)
        show(label, q)
    x, errors = test[0][0], []
    with torch.inference_mode():
        want = net(x)
        for n, m in layers.items():
            use("")
            m.mode = "a"
            errors.append((((q(x) - want).norm() / want.norm()).item(), n, m.peak / least_squares(seen[m])))
    print("  worst layers (error alone, largest value / least-squares range):",
          ", ".join(f"{n} {e:.1%} {r:.1f}x" for e, n, r in sorted(errors, reverse=True)[:5]), flush=True)
