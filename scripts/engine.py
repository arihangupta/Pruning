"""TensorRT engines (fp32, fp16, int8) for one image at a time. They only work on the GPU type they were built on."""
import copy
import io

import tensorrt as trt
import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.fusion import fuse_conv_bn_eval

from data import batches


class Quantized(nn.Module):
    """A conv or linear layer with int8 weights (per channel) and int8 input (range from calibration images)."""

    def __init__(self, layer, clip):
        super().__init__()
        self.layer, self.clip, self.peaks = layer, clip, []
        self.register_buffer("scale", layer.weight.detach().abs().flatten(1).amax(1).clamp_min(1e-8) / 127)
        self.register_buffer("zero", torch.zeros(len(self.scale), dtype=torch.int32))

    def forward(self, x):
        if self.training:  # calibration
            v = x.abs().flatten()
            self.peaks.append((v[::max(1, len(v) // 100000)].quantile(0.99999) if self.clip else v.max()).item())
            return self.layer(x)
        x = torch.fake_quantize_per_tensor_affine(x, self.peak / 127, 0, -128, 127)
        w = torch.fake_quantize_per_channel_affine(self.layer.weight, self.scale, self.zero, 0, -128, 127)
        if isinstance(self.layer, nn.Linear):
            return F.linear(x, w, self.layer.bias)
        return F.conv2d(x, w, self.layer.bias, self.layer.stride, self.layer.padding)


def quantize(net, ds):
    net = copy.deepcopy(net)
    for m in list(net.modules()):  # merge BatchNorm into the convolution before it
        kids = dict(m.named_children())
        for c, b in [(f"conv{i}", f"bn{i}") for i in (1, 2, 3)] + [("0", "1")]:
            if isinstance(kids.get(b), nn.BatchNorm2d):
                setattr(m, c, fuse_conv_bn_eval(kids[c], kids[b]))
                setattr(m, b, nn.Identity())
    layers = [(m, n, c) for m in net.modules() for n, c in m.named_children() if isinstance(c, (nn.Conv2d, nn.Linear))]
    clip = not hasattr(net, "blocks")  # rare extreme values ruin the range of ResNets, but ViTs need them
    quantized = [Quantized(c, clip).to(c.weight.device) for _, _, c in layers]
    for (m, n, _), q in zip(layers, quantized):
        setattr(m, n, q.train())
    with torch.no_grad():
        for i, (x, _) in enumerate(batches(ds, "train", 32, epoch=0)):
            if i < 16:  # 512 training images
                net(x)
            else:
                break
    for q in quantized:
        q.peak = max(1e-8, sum(q.peaks) / len(q.peaks) if clip else max(q.peaks))
    return net.eval()


def to_onnx(net):
    f = io.BytesIO()
    torch.onnx.export(net.cpu(), torch.randn(1, 3, 224, 224), f, input_names=["x"], output_names=["y"], opset_version=17, dynamo=False)
    return f.getvalue()


def build(net, ds, precision):
    """Serialized engine for a trained PyTorch model."""
    onnx = to_onnx(quantize(net, ds) if precision == "int8" else copy.deepcopy(net))
    builder = trt.Builder(trt.Logger(trt.Logger.ERROR))
    graph = builder.create_network(0)
    parser = trt.OnnxParser(graph, trt.Logger(trt.Logger.ERROR))
    assert parser.parse(onnx), [str(parser.get_error(i)) for i in range(parser.num_errors)]
    cfg = builder.create_builder_config()
    if precision != "fp32":
        cfg.set_flag(trt.BuilderFlag.FP16)  # int8 engines: layers without int8 (normalization, softmax) run in fp16
    if precision == "int8":
        cfg.set_flag(trt.BuilderFlag.INT8)
    engine = builder.build_serialized_network(graph, cfg)
    assert engine, "TensorRT build failed"
    return bytes(engine)


class Engine:
    def __init__(self, path):
        self.engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(path.read_bytes())
        self.context = self.engine.create_execution_context()

    def __call__(self, x):
        assert x.shape == (1, 3, 224, 224), "the engines take one image at a time"
        x = x.contiguous()
        y = torch.empty(tuple(self.context.get_tensor_shape("y")), device=x.device)
        self.context.set_tensor_address("x", x.data_ptr())
        self.context.set_tensor_address("y", y.data_ptr())
        assert self.context.execute_async_v3(torch.cuda.current_stream().cuda_stream), "TensorRT inference failed"
        return y


def memory(path):
    """GPU memory in MB: the loaded engine, and the same with its working memory for one image."""
    for _ in range(2):  # the first time also loads what all engines share
        free = torch.cuda.mem_get_info()[0]
        engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(path.read_bytes())
        context, work = engine.create_execution_context_without_device_memory(), engine.device_memory_size
        loaded = free - torch.cuda.mem_get_info()[0]
        del context, engine
    assert loaded > 0, "no memory use was measured"
    return [loaded / 1e6, (loaded + work) / 1e6]
