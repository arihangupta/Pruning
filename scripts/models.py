"""ResNet-50 and ViTs. A pruned model is the same standard architecture with narrower layers, holding the strongest weights."""
import timm
import torch
from torchvision.models import resnet50

VIT_WIDTH = {"vit_tiny": 192, "vit_small": 384, "vit_base": 768}


def build(arch, classes, keep=1.0, pretrained=False):
    """`keep` = fraction of the width kept: inner bottleneck channels (ResNet); embedding, heads and MLP (ViT)."""
    if arch == "resnet50":
        net = resnet50(weights="IMAGENET1K_V2" if pretrained else None, width_per_group=int(64 * keep))
        net.fc = torch.nn.Linear(2048, classes)
        return net
    return timm.create_model(f"{arch}_patch16_224.augreg_in21k_ft_in1k", pretrained=pretrained, num_classes=classes,
                             embed_dim=int(VIT_WIDTH[arch] * keep))


def top(score, k):
    return score.topk(k).indices.sort().values


def prune(net, small):
    """Fill `small` with the channels of `net` that have the largest weight norm."""
    w, s = net.state_dict(), small.state_dict()
    if hasattr(net, "layer1"):
        for p in [k[:-len("conv1.weight")] for k in w if k.endswith(".conv1.weight")]:
            a, b = (top(w[p + f"conv{i}.weight"].flatten(1).norm(dim=1), len(s[p + f"conv{i}.weight"])) for i in (1, 2))
            w[p + "conv1.weight"], w[p + "conv2.weight"] = w[p + "conv1.weight"][a], w[p + "conv2.weight"][b][:, a]
            w[p + "conv3.weight"] = w[p + "conv3.weight"][:, b]
            for bn, i in (("bn1", a), ("bn2", b)):
                for t in ("weight", "bias", "running_mean", "running_var"):
                    w[p + f"{bn}.{t}"] = w[p + f"{bn}.{t}"][i]
    else:
        D, d, H = net.embed_dim, small.embed_dim, net.blocks[0].attn.num_heads
        rows = [v.flatten(1) for k, v in w.items() if k.endswith(("patch_embed.proj.weight", "attn.proj.weight", "fc2.weight"))]
        e = top(torch.cat(rows, 1).norm(dim=1), d)  # one choice of embedding dimensions for the whole network
        for p in [k[:-len("attn.qkv.weight")] for k in w if k.endswith("attn.qkv.weight")]:
            score = w[p + "attn.qkv.weight"].view(3, H, D // H, D).norm(dim=(0, 3))
            h = torch.cat([i * (D // H) + top(score[i], d // H) for i in range(H)])  # the same share of every head
            qkv = torch.cat([h, h + D, h + 2 * D])
            m = top(w[p + "mlp.fc1.weight"].norm(dim=1) * w[p + "mlp.fc2.weight"].norm(dim=0), 4 * d)
            for t in ("weight", "bias"):
                w[p + f"attn.qkv.{t}"], w[p + f"mlp.fc1.{t}"] = w[p + f"attn.qkv.{t}"][qkv], w[p + f"mlp.fc1.{t}"][m]
                w[p + f"attn.qkv.{t}"][:d] *= (d / D) ** 0.5  # attention divides by sqrt(head width), which shrank
            w[p + "attn.proj.weight"], w[p + "mlp.fc2.weight"] = w[p + "attn.proj.weight"][:, h], w[p + "mlp.fc2.weight"][:, m]
        for k, v in w.items():  # now the embedding dimension, wherever it still has the old size
            for dim in range(v.ndim):
                if v.shape[dim] == D and s[k].shape[dim] == d:
                    v = v.index_select(dim, e.to(v.device))
            w[k] = v
    small.load_state_dict(w)
    return small
