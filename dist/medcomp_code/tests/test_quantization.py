"""Quantization logic. REAL here: ONNX export with Q/DQ + onnxruntime, torchao int8 conversion on the CPU, simulated int4.
MOCKED: the TensorRT engine report (made-up JSON in the documented format) and torchao's int4 GPU kernels."""
import copy
import json

import numpy as np
import pytest
import torch
import torch.nn as nn

from shared import backends, config, models, precision, qdq

config.TINY_MODELS = False


def small_vit():
    return models.build(models.arch_deploy_vit(8, 64, 32, 2, [1, 2], [64, 96])).eval()


def small_resnet():
    return models.build(models.arch_resnet(8, [8, 16, 16, 24])).eval()


def test_batchnorm_folding_keeps_the_function():
    m = small_resnet()
    x = torch.randn(4, 3, 224, 224)
    with torch.inference_mode():
        assert torch.allclose(m(x), qdq.fold_batchnorm(copy.deepcopy(m))(x), atol=1e-4)


@pytest.mark.parametrize("make", [small_resnet, small_vit])
def test_explicit_qdq_covers_every_conv_and_linear(make, tmp_path):
    import onnx
    import onnxruntime as ort
    m = make()
    x = torch.randn(8, 3, 224, 224)
    q = qdq.insert(copy.deepcopy(m))
    qdq.calibrate(q, [x], "entropy")
    blob = backends.export_onnx(q)
    g = onnx.load_from_string(blob).graph
    prod = {o: n for n in g.node for o in n.output}

    def quantized(node):
        for i in node.input[:2]:
            n = prod.get(i)
            while n is not None and n.op_type == "Transpose":      # linear weights: DequantizeLinear -> Transpose -> MatMul
                n = prod.get(n.input[0])
            if n is None or n.op_type != "DequantizeLinear":
                return False
        return True
    n_layers = len(precision.weight_layers(m))
    ops = [n for n in g.node if n.op_type in ("Conv", "Gemm", "MatMul")]
    assert sum(map(quantized, ops)) == n_layers
    weight_dq = [n for n in g.node if n.op_type == "QuantizeLinear" and len([a for a in n.attribute if a.name == "axis"])]
    assert len(weight_dq) >= n_layers
    y = ort.InferenceSession(blob, providers=["CPUExecutionProvider"]).run(None, {"input": x.numpy()})[0]
    with torch.inference_mode():
        yq, yf = q(x).numpy(), m(x).numpy()
    assert np.abs(y - yq).max() < 0.1 * max(1e-3, np.abs(yf).max())
    assert y.shape == (8, 8)


def inspector_json(model, typ, skip=(), fused=True):
    """MOCK of EngineInspector output (documented fields: Name, LayerType, Inputs, Outputs, Weights{Type, Count})."""
    L = []
    for n, m in precision.weight_layers(model).items():
        op = "Conv" if isinstance(m, nn.Conv2d) else "MatMul"
        t = "Float" if n in skip else typ
        L.append({"Name": f"{precision.onnx_scope(n)}/{op}" + (f" + {precision.onnx_scope(n)}/Relu" if fused else ""), "LayerType": "CaskadeConvolution",
                  "Inputs": [{"Name": "x", "Format/Datatype": t}], "Outputs": [], "Weights": {"Type": t, "Count": int(m.weight.numel())}})
    return json.dumps({"Layers": L, "Bindings": ["input", "logits"]})


def test_trt_report_reads_layer_precisions_from_mocked_inspector():
    m = small_resnet()
    r = precision.trt_report(m, inspector_json(m, "Int8"), "fp16")
    assert r["weight_pct_by_precision"] == {"int8": 100.0}
    n = sum(p.numel() for p in m.parameters())
    assert n * 0.9 < r["weight_bytes"] < n * 1.6
    r = precision.trt_report(m, inspector_json(m, "Int8", skip=("fc",)), "fp16")
    assert r["layer_precision"]["fc"] == "fp32" and r["weight_pct_by_precision"]["int8"] < 100
    names = [k for k, v in r["layer_precision"].items() if v == "int8"]
    assert "layer1.0.conv1" in names and "layer2.0.downsample.0" in names


def test_int8_engine_without_int8_layers_is_an_error(monkeypatch):
    m = small_vit()
    monkeypatch.setattr(backends, "inspect_trt_engine", lambda *_a, **_k: inspector_json(m, "Half"))
    with pytest.raises(precision.LayerSkippedError):
        backends.trt_precision_report(m, "int8", b"engine")
    assert backends.trt_precision_report(m, "fp16", b"engine")["weight_pct_by_precision"] == {"fp16": 100.0}


def test_layers_missing_from_the_report_are_not_assumed():
    m = small_vit()
    assert precision.trt_report(m, json.dumps({"Layers": ["only a name"]}), "fp32")["weight_pct_unreported"] == 100.0


def test_torchao_int8_on_cpu_quantizes_every_linear():
    pytest.importorskip("torchao")
    m = small_vit()
    q = backends.apply_torchao(m, "int8wo", device="cpu")
    precision.verify_all_linear(q, "int8")
    x = torch.randn(4, 3, 224, 224)
    with torch.inference_mode():
        assert torch.nn.functional.cosine_similarity(m(x), q(x)).min() > 0.98
    lin = [x for x in m.modules() if isinstance(x, nn.Linear)]
    n_lin, rows = sum(x.weight.numel() for x in lin), sum(x.out_features for x in lin)
    rest = 4 * (sum(p.numel() for p in m.parameters()) - n_lin)
    assert n_lin + rest <= precision.torchao_bytes(q) <= n_lin + rest + 12 * rows + 64      # int8 weights + per-row scales/zero points


def test_int4_refuses_a_width_that_torchao_would_silently_skip():
    pytest.importorskip("torchao")
    bad = models.build(models.arch_deploy_vit(8, 72, 24, 1, [2], [80])).eval()
    with pytest.raises(precision.LayerSkippedError, match="silently skip"):
        backends.apply_torchao(bad, "int4wo", device="cpu")


def test_verify_fails_loudly_if_one_layer_was_skipped():
    pytest.importorskip("torchao")
    from torchao.quantization import Int8WeightOnlyConfig, quantize_
    m = small_vit()
    quantize_(m, Int8WeightOnlyConfig(), filter_fn=lambda mod, fqn: isinstance(mod, nn.Linear) and fqn != "head")
    with pytest.raises(precision.LayerSkippedError, match="head"):
        precision.verify_all_linear(m, "int8")


def test_simulated_int4():
    m = small_resnet()
    s = precision.simulate_int4_weights(copy.deepcopy(m))
    for n, layer in precision.weight_layers(s).items():
        assert all(len(row.unique()) <= 16 for row in layer.weight.flatten(1)), n
    assert torch.equal(s.bn1.weight, m.bn1.weight)


def test_simulated_int4_and_resnet_torchao_are_out_of_the_benchmarks():
    import efficiency_bench as eb
    assert ("int4", "simulated") in {(p, b) for p, b, _ in config.variants_for("resnet")}
    assert not any(b == "torchao_gpu" for _, b, _ in config.variants_for("resnet"))
    assert {(p, b) for p, b, _ in config.variants_for("deploy_vit") if b == "torchao_gpu"} == {("fp32", "torchao_gpu"), ("int8", "torchao_gpu"), ("int4", "torchao_gpu")}
    assert "simulated" not in set(eb.planned_table()["backend"])
