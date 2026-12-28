"""Conversion of tensor-only wrappers to OpenVINO IR and export-time IR checks."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import openvino as ov
import openvino.opset13 as opset
import torch
from openvino import opset5
from openvino.frontend.pytorch import ConversionExtension, ModuleExtension
from torch import nn

from .export_modules import GatedDeltaRule

L2NORM_EPS = 1e-6


def _axes(*values: int) -> ov.Output:
    return opset.constant(np.array(values, dtype=np.int64)).output(0)


def _l2norm(x: ov.Output) -> ov.Output:
    # x / sqrt(sum(x^2) + eps), in the form FuseL2NormIntoGDN folds into the GatedDeltaNet kernel.
    sum_sq = opset.reduce_sum(opset.multiply(x, x), _axes(-1), keep_dims=True)
    inv = opset.divide(opset.constant(np.float32(1.0)), opset.sqrt(opset.add(sum_sq, opset.constant(np.float32(L2NORM_EPS)))))
    return opset.multiply(x, inv).output(0)


def gated_delta_rule_loop(context) -> list[ov.Output]:
    """``GatedDeltaRule`` as the recurrent Loop matched by OpenVINO's FuseGDNLoop.

    Inputs q, k [B, L, H, K], v [B, L, H, V], g, beta [B, L, H], state [B, H, K, V]; outputs
    core [B, L, H, V] and the final state. Per step: S = S * exp(g); S += k (beta (v - k S)); o = q S.
    """
    q, k, v, g, beta, state0 = (context.get_input(i) for i in range(6))
    bhld, bhl = _axes(0, 2, 1, 3), _axes(0, 2, 1)
    q = opset.transpose(_l2norm(q), bhld).output(0)
    k = opset.transpose(_l2norm(k), bhld).output(0)
    v = opset.transpose(v, bhld).output(0)
    g = opset.transpose(g, bhl).output(0)
    beta = opset.transpose(beta, bhl).output(0)
    head = opset.gather(opset.shape_of(q), opset.constant(np.int64(3)), opset.constant(np.int64(0)))
    q = opset.divide(q, opset.power(opset.convert(head, ov.Type.f32), opset.constant(np.float32(0.5)))).output(0)
    seq = opset.gather(opset.shape_of(q), opset.constant(np.int64(2)), opset.constant(np.int64(0)))

    # Body shapes stay dynamic; the Loop re-infers them once the model is reshaped to static inputs.
    params = [
        opset.parameter(shape, ov.Type.f32)
        for shape in ([-1, -1, 1, -1], [-1, -1, 1, -1], [-1, -1, 1, -1], [-1, -1, 1], [-1, -1, 1], [-1, -1, -1, -1], [-1, -1, -1, -1])
    ]
    bq, bk, bv, bg, bb, bs, bo = params
    step = opset.parameter([], ov.Type.i64)
    gated = opset.multiply(bs, opset.unsqueeze(opset.exp(bg), _axes(-1)))
    k_col = opset.unsqueeze(opset.squeeze(bk, _axes(2)), _axes(-1))
    projected = opset.reduce_sum(opset.multiply(gated, k_col), _axes(-2), keep_dims=False)
    delta = opset.multiply(opset.subtract(opset.squeeze(bv, _axes(2)), projected), bb)
    new_state = opset.add(gated, opset.multiply(k_col, opset.unsqueeze(delta, _axes(-2))))
    q_col = opset.unsqueeze(opset.squeeze(bq, opset.constant(np.int64(2))), _axes(-1))
    out = opset.reduce_sum(opset.multiply(new_state, q_col), _axes(-2), keep_dims=True)
    new_buffer = opset.scatter_update(bo, opset.unsqueeze(step, opset.constant(np.int64(0))), out, opset.constant(np.int64(2)))
    body = ov.Model([opset.result(opset.constant(True)), opset.result(new_state), opset.result(new_buffer)], [*params, step])

    loop = opset5.loop(seq, opset.constant(True))
    loop.set_function(body)
    loop.set_special_body_ports([len(params), 0])
    for param, value in zip(params[:5], (q, k, v, g, beta)):
        loop.set_sliced_input(param, value, 0, 1, 1, -1, 2)
    loop.set_merged_input(bs, state0, body.results[1].output(0))
    buffer0 = opset.broadcast(opset.constant(np.float32(0)), opset.shape_of(v))
    loop.set_merged_input(bo, buffer0.output(0), body.results[2].output(0))
    core = loop.get_iter_value(body.results[2].output(0), -1)
    final_state = loop.get_iter_value(body.results[1].output(0), -1)
    flat = _axes(-1)
    return [opset.concat([opset.reshape(core, flat, False), opset.reshape(final_state, flat, False)], 0).output(0)]


def gdn_extensions() -> list:
    """Convert every ``GatedDeltaRule`` call to the Loop OpenVINO fuses into its native GatedDeltaNet op."""
    return [
        ModuleExtension(
            GatedDeltaRule, "GatedDeltaRule", evaluate=lambda module, *args: module(*args), convert=lambda module, target_op, *args: target_op(*args)
        ),
        ConversionExtension("GatedDeltaRule", gated_delta_rule_loop),
    ]


def convert(module: nn.Module, example: dict[str, np.ndarray], output_names: list[str], extensions: list | None = None) -> ov.Model:
    tensors = tuple(torch.from_numpy(np.ascontiguousarray(v)) for v in example.values())
    module.eval()
    start = time.perf_counter()
    with torch.no_grad():
        ov_model = ov.convert_model(module, example_input=tensors, extension=extensions or [], input=[ov.PartialShape(list(t.shape)) for t in tensors])
    ov_model.reshape({i: ov.PartialShape(list(v.shape)) for i, v in enumerate(example.values())})
    for port, name in zip(ov_model.inputs, example):
        port.get_tensor().set_names({name})
    if len(ov_model.outputs) != len(output_names):
        raise RuntimeError(f"IR has {len(ov_model.outputs)} outputs, contract expects {len(output_names)}")
    for port, name in zip(ov_model.outputs, output_names):
        port.get_tensor().set_names({name})
    print(f"    converted in {time.perf_counter() - start:.1f}s, {len(ov_model.get_ops())} ops", flush=True)
    return ov_model


def io_contract(ov_model: ov.Model) -> dict[str, Any]:
    def port(p):
        shape = [int(d.get_length()) if d.is_static else -1 for d in p.get_partial_shape()]
        return {"name": p.get_any_name(), "shape": shape, "type": p.get_element_type().get_type_name()}

    return {"inputs": [port(p) for p in ov_model.inputs], "outputs": [port(p) for p in ov_model.outputs]}


def ir_has_weight(ov_model: ov.Model, weight: torch.Tensor) -> bool:
    reference = weight.detach().float().cpu().numpy()
    shapes = {reference.shape, reference.T.shape}
    for op in ov_model.get_ordered_ops():
        if op.get_type_name() != "Constant" or tuple(op.get_output_shape(0)) not in shapes:
            continue
        data = op.get_data()
        if data.dtype not in (np.float32, np.float16):
            continue
        expected = reference.astype(data.dtype)
        if (data.shape == expected.shape and np.array_equal(data, expected)) or (data.shape == expected.T.shape and np.array_equal(data, expected.T)):
            return True
    return False


def check_weights(ov_model: ov.Model, weights: dict[str, torch.Tensor]) -> dict[str, bool]:
    result = {name: ir_has_weight(ov_model, w) for name, w in weights.items()}
    if not all(result.values()):
        raise RuntimeError(f"IR weights do not match the checkpoint: {result}")
    return result


def save_and_reload(core: ov.Core, ov_model: ov.Model, path: Path, weight_format: str) -> ov.Model:
    """Save the IR and return it read back, so checks run on exactly what was written."""
    ov.save_model(ov_model, path, compress_to_fp16=weight_format == "fp16")
    return core.read_model(path)


class Compiled:
    def __init__(self, core: ov.Core, ov_model: ov.Model, device: str, precision: str, shapes: dict[str, list[int]] | None = None):
        if shapes:
            # Compile dynamic axes at concrete shapes: the Arc plugin has miscompiled dynamic-shape graphs.
            ov_model = ov_model.clone()
            ov_model.reshape({name: ov.PartialShape(shape) for name, shape in shapes.items()})
        self.compiled = core.compile_model(ov_model, device, {"INFERENCE_PRECISION_HINT": precision})
        self.request = self.compiled.create_infer_request()
        hint = self.compiled.get_property("INFERENCE_PRECISION_HINT")
        self.precision = hint.get_type_name() if isinstance(hint, ov.Type) else str(hint)
        if self.precision != precision:
            raise RuntimeError(f"{device} is running {self.precision}, requested {precision}")

    def __call__(self, inputs: dict[str, np.ndarray]) -> list[np.ndarray]:
        self.request.infer(inputs)
        return [self.request.get_output_tensor(i).data.copy() for i in range(len(self.compiled.outputs))]
