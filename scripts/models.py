"""ResNet-50 and ViTs, and structured pruning: the most important units are copied into a smaller network."""
import timm
import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models.resnet import Bottleneck, ResNet, resnet50

from config import MULTILABEL
from data import DEV, batches


class Slim(ResNet):
    """ResNet-50 with the given stage widths instead of 64, 128, 256 and 512."""

    def __init__(self, widths, classes):
        self.widths = dict(zip((64, 128, 256, 512), widths))
        super().__init__(Bottleneck, [3, 4, 6, 3])
        self.fc = nn.Linear(4 * widths[3], classes)

    def _make_layer(self, block, planes, *args, **kwargs):
        return super()._make_layer(block, self.widths[planes], *args, **kwargs)


class Attention(nn.Module):
    """Standard attention with any number of heads (64 wide each, as in ViT-Tiny, Small and Base)."""

    def __init__(self, dim, heads):
        super().__init__()
        self.heads, self.qkv, self.proj = heads, nn.Linear(dim, 3 * 64 * heads), nn.Linear(64 * heads, dim)

    def forward(self, x, attn_mask=None):
        n, tokens, _ = x.shape
        q, k, v = self.qkv(x).reshape(n, tokens, 3, self.heads, 64).permute(2, 0, 3, 1, 4).unbind(0)
        a = (q @ k.transpose(-2, -1) / 8).softmax(-1)  # TensorRT 10.7 miscalculates F.scaled_dot_product_attention
        return self.proj((a @ v).transpose(1, 2).reshape(n, tokens, 64 * self.heads))


def build(arch, classes, **kwargs):
    """ImageNet-pretrained network with a new last layer."""
    if arch != "resnet50":
        return timm.create_model(f"{arch}_patch16_224.augreg_in21k_ft_in1k", **{"pretrained": True, "num_classes": classes, **kwargs})
    net = resnet50(weights="IMAGENET1K_V2")
    net.fc = nn.Linear(2048, classes)
    return net


def restore(arch, w):
    """The network that fits the weights `w`, pruned or not."""
    if arch == "resnet50":
        net = Slim([len(w[f"layer{i}.0.conv1.weight"]) for i in (1, 2, 3, 4)], len(w["fc.bias"]))
    else:
        dim = w["pos_embed"].shape[2]
        net = build(arch, len(w["head.bias"]), pretrained=False, embed_dim=dim)
        for i, b in enumerate(net.blocks):
            hidden = len(w[f"blocks.{i}.mlp.fc1.bias"])
            b.attn = Attention(dim, len(w[f"blocks.{i}.attn.qkv.bias"]) // 192)
            b.mlp.fc1, b.mlp.fc2 = nn.Linear(dim, hidden), nn.Linear(hidden, dim)
    net.load_state_dict(w)
    return net.to(DEV).eval()


def task_loss(z, y, ds):
    return F.binary_cross_entropy_with_logits(z, y) if ds == MULTILABEL else F.cross_entropy(z, y)


def top(score, k):
    return score.topk(k).indices.sort().values.cpu()


def prune(arch, net, ds, keep):
    return prune_resnet(net, ds, keep) if arch == "resnet50" else prune_vit(arch, net, ds, keep)


def prune_resnet(net, ds, keep):
    """Stage by stage: score the channels, remove the weakest, then retrain only that stage for 150 batches.
    Channel c is inner channel c and output channels 4c to 4c+3 in every block of the stage."""
    for i in (1, 2, 3, 4):
        c = top(channel_scores(net, ds, i), int(net.widths[32 * 2 ** i] * keep))
        out, w = (4 * c[:, None] + torch.arange(4)).flatten(), net.cpu().state_dict()
        for k in [k for k in w if k.startswith(f"layer{i}.") and w[k].ndim]:
            _, block, layer = k.split(".", 2)
            w[k] = w[k][out if layer.startswith(("conv3", "bn3", "downsample")) else c]
            if layer.startswith(("conv2", "conv3")):
                w[k] = w[k][:, c]
            elif layer == "conv1.weight" and block != "0":
                w[k] = w[k][:, out]
        for k in ["fc.weight"] if i == 4 else [f"layer{i + 1}.0.conv1.weight", f"layer{i + 1}.0.downsample.0.weight"]:
            w[k] = w[k][:, out]  # the layers that read this stage's output
        if i == 1 and len(out) == 64:  # as wide as its input: ResNet then has no shortcut layer here
            w = {k: v for k, v in w.items() if not k.startswith("layer1.0.downsample")}
        net = restore("resnet50", w).train().requires_grad_(False)
        stage = getattr(net, f"layer{i}").requires_grad_(True)
        opt = torch.optim.Adam(stage.parameters(), lr=3e-4)
        for _, (x, y) in zip(range(150), batches(ds, "train", 32, epoch=i)):
            opt.zero_grad()
            task_loss(net(x), y, ds).backward()
            opt.step()
        net.eval().requires_grad_(True)
    return net


def channel_scores(net, ds, i):
    """Activation norm x gradient norm x weight size of every channel of stage i, from 50 training batches."""
    stage, n, acts, act, grad = getattr(net, f"layer{i}"), net.widths[32 * 2 ** i], {}, 0, 0
    hook = stage.register_forward_hook(lambda m, x, out: acts.update(out=out.detach()))
    for _, (x, y) in zip(range(50), batches(ds, "train", 32, epoch=0)):
        net.zero_grad()
        task_loss(net(x), y, ds).backward()
        act += acts["out"].transpose(0, 1).reshape(n, -1).norm(dim=1)
        grad += sum(b.conv3.weight.grad.reshape(n, -1).norm(dim=1) for b in stage)
    hook.remove()
    return act * grad * sum(b.conv3.weight.detach().abs().reshape(n, -1).sum(1) for b in stage)


def prune_vit(arch, net, ds, keep):
    """All at once: whole heads and MLP neurons, each ranked across all layers, and embedding dimensions."""
    heads, mlp, embed = vit_scores(net, ds)
    w, e = net.cpu().state_dict(), top(embed, int(len(embed) * keep))
    cut_h, cut_m = (torch.cat(s).sort().values[int(len(torch.cat(s)) * (1 - keep))] for s in (heads, mlp))
    for i, (h, m) in enumerate(zip(heads, mlp)):
        p, n = f"blocks.{i}.", int((m >= cut_m).sum())
        h = (64 * top(h, max(1, int((h >= cut_h).sum())))[:, None] + torch.arange(64)).flatten()
        m = top(m, max(32, 32 * round(n / 32)))  # multiples of 32 run efficiently on the GPU
        qkv = torch.cat([h + j * net.embed_dim for j in range(3)])
        for k, rows in (("attn.qkv", qkv), ("mlp.fc1", m)):
            w[p + k + ".weight"], w[p + k + ".bias"] = w[p + k + ".weight"][rows][:, e], w[p + k + ".bias"][rows]
        for k, columns in (("attn.proj", h), ("mlp.fc2", m)):
            w[p + k + ".weight"], w[p + k + ".bias"] = w[p + k + ".weight"][e][:, columns], w[p + k + ".bias"][e]
    for k in w:
        if "norm" in k or k.startswith("patch_embed"):
            w[k] = w[k][e]
        elif k in ("pos_embed", "cls_token", "head.weight"):
            w[k] = w[k][..., e]
    return restore(arch, w)


def vit_scores(net, ds):
    """Taylor scores (activation x gradient)^2 of heads, MLP neurons and embedding dimensions, from 50 batches of 8 images."""
    saved, blocks = {}, net.blocks

    def save(module, x):
        x[0].retain_grad()
        saved[module] = x[0]
    norms = [n for b in blocks for n in (b.norm1, b.norm2)] + [net.norm]  # these read the embedding
    hooks = [m.register_forward_pre_hook(save) for m in norms + [m for b in blocks for m in (b.attn.proj, b.mlp.act)]]
    heads, mlp, embed = [0] * len(blocks), [0] * len(blocks), 0
    for _, (x, y) in zip(range(50), batches(ds, "train", 8, epoch=0, augment=True)):
        net.zero_grad()
        task_loss(net(x), y, ds).backward()
        s = {m: (v * v.grad).sum((0, 1)).detach() for m, v in saved.items()}
        heads = [a + s[b.attn.proj].view(-1, 64).sum(1) ** 2 for a, b in zip(heads, blocks)]
        mlp = [a + s[b.mlp.act] ** 2 for a, b in zip(mlp, blocks)]
        embed = embed + sum(s[n] for n in norms) ** 2
    for h in hooks:
        h.remove()
    return heads, mlp, embed
