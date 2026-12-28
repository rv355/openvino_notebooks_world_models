#!/usr/bin/env python3
"""Convert InternVLA-A1.5 to OpenVINO IR and validate the IRs against the PyTorch reference.

IRs (FP16-compressed weights, static shapes; L = prefix length, N = learnable tokens = 50, C = action
chunk = 50, S = Euler steps = 10):

* ``vision_encoder.xml``  pixel_values [cameras, 256, 1536] (224x224 cameras, free axis) -> image_embeds
  [cameras*64, 2048]. Cameras run as one batch; the runtime compiles it at each concrete camera count.
* ``prefix_encoder.xml``  input_ids/attention_mask [1, L], image_embeds [64*max_cameras, 2048],
  position_ids [3, 1, L] -> post-RoPE ``key_<i>``/``value_<i>`` [1, 2, L, 256] of each full-attention layer.
* ``action_head.xml``     noise [1, C, 32], time_embs [S, 1024], prefix K/V, learnable_attn_bias,
  learnable_position_ids, action_attn_bias, action_position_ids -> actions [1, C, 32]: the learnable
  foresight tokens once, then all S Euler steps of the action expert.

Each IR is read back from disk and validated with OpenVINO on ``--validate-device`` against the PyTorch
FP32 tensors that the notebook saved in ``--reference-dir``.
"""

from __future__ import annotations

import argparse
import gc
import json
import shutil
import time
from pathlib import Path

import numpy as np
import openvino as ov
import torch

from internvla_a import reference as ref  # loads the patched Qwen3.5 and the reference package first

from lerobot.dataset_schemas import get_schema  # noqa: E402
from lerobot.policies.internvla_a1_5.action_tokens import ensure_qwen35_action_tokens  # noqa: E402
from transformers.models.qwen3_vl import Qwen3VLProcessor  # noqa: E402

from internvla_a.export_modules import ActionHead, BatchedVisionEncoder, PrefixEncoder, full_attention_layers  # noqa: E402
from internvla_a.ir import Compiled, check_weights, convert, gdn_extensions, io_contract, save_and_reload  # noqa: E402
from internvla_a.orchestration import (  # noqa: E402
    ATTENTION_MASK_VALUE,
    euler_times,
    metrics,
    pack_image_embeds,
    pad_prefix,
    split_suffix_bias,
    suffix_attention_bias,
    suffix_position_ids,
    time_embedding,
)

IMAGE_TOKENS_PER_CAMERA = 64
PATCHES_PER_CAMERA = 16 * 16
GATES = {"image_embeds_cosine": 0.9999, "kv_cosine": 0.9999, "actions_model_rel_l2": 0.01}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True, help="InternVLA-A1.5-base checkpoint directory")
    parser.add_argument("--vlm-model", type=Path, required=True, help="Qwen3.5-2B directory")
    parser.add_argument("--reference-dir", type=Path, required=True, help="PyTorch reference tensors")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--prefix-len", type=int, default=512, help="Static (right-padded) prefix length")
    parser.add_argument("--max-cameras", type=int, default=3)
    parser.add_argument("--validate-device", default="CPU")
    parser.add_argument("--validate-precision", choices=("f16", "f32"), default="f32")
    return parser.parse_args()


def gate(name: str, value: float, limit: float, higher_is_better: bool) -> bool:
    ok = value >= limit if higher_is_better else value <= limit
    print(f"    {'PASS' if ok else 'FAIL'} {name}: {value:.6g} ({'>=' if higher_is_better else '<='} {limit})", flush=True)
    return bool(ok)


def main() -> None:
    args = parse_args()
    torch.manual_seed(0)
    policy = ref.load_policy(args.checkpoint, args.vlm_model)
    contract = ref.model_contract(policy)
    config = policy.config

    processor = Qwen3VLProcessor.from_pretrained(args.vlm_model)
    ensure_qwen35_action_tokens(processor.tokenizer)
    pad_token_id = int(processor.tokenizer.pad_token_id)
    if pad_token_id == contract["image_token_id"]:
        raise RuntimeError("Pad token collides with the image token")

    case = {p.stem: np.load(p) for p in args.reference_dir.glob("*.npy")}
    kv_ref = dict(np.load(args.reference_dir / "prefix_kv.npz"))
    prefix_len, max_cameras = args.prefix_len, args.max_cameras
    max_image_tokens = IMAGE_TOKENS_PER_CAMERA * max_cameras
    num_learnable, chunk = config.num_learnable_tokens, config.chunk_size
    full_layers = full_attention_layers(contract["layer_types"])
    kv_names = [f"{kind}_{i}" for i in full_layers for kind in ("key", "value")]
    channels = case["pixel_values"].shape[-1]
    pixel_values = case["pixel_values"][0].reshape(-1, PATCHES_PER_CAMERA, channels)
    if pixel_values.shape[0] > max_cameras or case["input_ids"].shape[-1] > prefix_len:
        raise ValueError("The reference sample does not fit the export profile")
    if any(g != [1, 16, 16] for g in case["image_grid_thw"].reshape(-1, 3).tolist()):
        raise ValueError(f"Unexpected image grid {case['image_grid_thw'].tolist()}")

    padded = pad_prefix(case["input_ids"], case["attention_mask"], case["position_ids"], case["fast_token_mask"], prefix_len, pad_token_id)
    valid = int(padded["valid_len"])
    kv_padded = {k: np.pad(v, ((0, 0), (0, 0), (0, prefix_len - v.shape[2]), (0, 0))) for k, v in kv_ref.items()}
    bias = suffix_attention_bias(padded["attention_mask"], padded["fast_token_mask"], num_learnable, chunk)
    learnable_bias, action_bias = split_suffix_bias(bias, prefix_len, num_learnable)
    positions = suffix_position_ids(case["position_ids"], num_learnable + chunk)
    time_embs = time_embedding(euler_times(config.num_inference_steps), contract["expert_hidden_size"], config.min_period, config.max_period)

    def prefix_inputs(image_embeds: np.ndarray) -> dict[str, np.ndarray]:
        return {
            "input_ids": padded["input_ids"],
            "image_embeds": pack_image_embeds([image_embeds], max_image_tokens),
            "attention_mask": padded["attention_mask"],
            "position_ids": padded["position_ids"],
        }

    def head_inputs(kv: dict[str, np.ndarray], noise: np.ndarray) -> dict[str, np.ndarray]:
        return {
            "noise": noise.astype(np.float32),
            "time_embs": time_embs,
            **{name: kv[name] for name in kv_names},
            "learnable_attn_bias": learnable_bias,
            "learnable_position_ids": np.ascontiguousarray(positions[:, :, :num_learnable]),
            "action_attn_bias": action_bias,
            "action_position_ids": np.ascontiguousarray(positions[:, :, num_learnable:]),
        }

    def min_kv_cosine(actual: dict[str, np.ndarray]) -> float:
        return min(metrics(kv_padded[k][:, :, :valid], actual[k][:, :, :valid])["cosine"] for k in kv_names)

    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    core = ov.Core()
    device, precision = args.validate_device, args.validate_precision
    passed: list[bool] = []
    irs = {}

    def export_ir(name, wrapper, example, output_names, weights, dynamic=None):
        ov_model = convert(wrapper, example, output_names, gdn_extensions())
        if dynamic:
            ov_model.reshape({k: ov.PartialShape(v) for k, v in dynamic.items()})
        ov_model = save_and_reload(core, ov_model, out_dir / f"{name}.xml", "fp16")
        irs[name] = {"contract": io_contract(ov_model), "weights_in_ir": check_weights(ov_model, weights)}
        return ov_model

    print("\n[vision_encoder]", flush=True)
    wrapper = BatchedVisionEncoder(policy, [1, 16, 16])
    visual = wrapper.visual
    ov_model = export_ir(
        "vision_encoder",
        wrapper,
        {"pixel_values": pixel_values},
        ["image_embeds"],
        {"blocks.0.mlp.linear_fc1.weight": visual.blocks[0].mlp.linear_fc1.weight, "merger.linear_fc2.weight": visual.merger.linear_fc2.weight},
        dynamic={"pixel_values": [-1, PATCHES_PER_CAMERA, channels]},
    )
    vision = Compiled(core, ov_model, device, precision, {"pixel_values": list(pixel_values.shape)})
    image_embeds = vision({"pixel_values": pixel_values})[0]
    noise_embeds = vision({"pixel_values": np.random.default_rng(0).standard_normal(pixel_values.shape).astype(np.float32)})[0]
    if np.abs(noise_embeds - image_embeds).max() <= 1e-3:
        raise RuntimeError("vision_encoder output does not depend on pixel_values")
    passed.append(gate("image_embeds cosine", metrics(case["image_embeds"], image_embeds)["cosine"], GATES["image_embeds_cosine"], True))
    del ov_model, wrapper, vision
    gc.collect()

    print("\n[prefix_encoder]", flush=True)
    wrapper = PrefixEncoder(policy, prefix_len)
    language_model = wrapper.language_model
    ov_model = export_ir(
        "prefix_encoder",
        wrapper,
        prefix_inputs(case["image_embeds"]),
        kv_names,
        {
            "layers.0.mlp.down_proj.weight": language_model.layers[0].mlp.down_proj.weight,
            "layers.3.self_attn.k_proj.weight": language_model.layers[3].self_attn.k_proj.weight,
            "layers.22.linear_attn.in_proj_qkv.weight": language_model.layers[22].linear_attn.in_proj_qkv.weight,
        },
    )
    prefix = Compiled(core, ov_model, device, precision)
    kv_ov = dict(zip(kv_names, prefix(prefix_inputs(case["image_embeds"]))))
    perturbed = prefix(prefix_inputs(case["image_embeds"] + 1.0))[-1]
    if np.abs(perturbed - kv_ov[kv_names[-1]]).max() <= 1e-3:
        raise RuntimeError("prefix_encoder output does not depend on image_embeds")
    passed.append(gate("prefix K/V min cosine (PyTorch image embeddings)", min_kv_cosine(kv_ov), GATES["kv_cosine"], True))
    kv_chain = dict(zip(kv_names, prefix(prefix_inputs(image_embeds))))
    del ov_model, wrapper, prefix
    gc.collect()

    print("\n[action_head]", flush=True)
    wrapper = ActionHead(policy)
    expert = wrapper.sampler.expert
    example = head_inputs(kv_padded, case["initial_noise"])
    with torch.no_grad():
        torch_actions = wrapper(*(torch.from_numpy(v) for v in example.values())).numpy()
    print(f"    PyTorch wrapper vs reference actions rel_l2: {metrics(case['actions_model'], torch_actions)['rel_l2']:.3e}", flush=True)
    ov_model = export_ir(
        "action_head",
        wrapper,
        example,
        ["actions"],
        {
            "action_out_proj.weight": policy.model.action_out_proj.weight,
            "action_in_proj.weight": policy.model.action_in_proj.weight,
            "expert.layers.3.self_attn.o_proj.weight": expert.layers[3].self_attn.o_proj.weight,
            "expert.layers.4.linear_attn.in_proj_qkv.weight": expert.layers[4].linear_attn.in_proj_qkv.weight,
            "expert.layers.7.mlp.down_proj.weight": expert.layers[7].mlp.down_proj.weight,
        },
    )
    head = Compiled(core, ov_model, device, precision)
    actions = head(example)[0]
    other_noise = head(head_inputs(kv_padded, np.random.default_rng(0).standard_normal(actions.shape)))[0]
    other_kv = head(head_inputs({k: v + 0.5 for k, v in kv_padded.items()}, case["initial_noise"]))[0]
    if np.abs(other_noise - actions).max() <= 1e-3 or np.abs(other_kv - actions).max() <= 1e-3:
        raise RuntimeError("action_head output does not depend on the noise and the prefix K/V")
    passed.append(gate("actions rel_l2 (PyTorch prefix K/V)", metrics(case["actions_model"], actions)["rel_l2"], GATES["actions_model_rel_l2"], False))
    chain = head(head_inputs(kv_chain, case["initial_noise"]))[0]
    passed.append(gate("actions rel_l2 (all OpenVINO)", metrics(case["actions_model"], chain)["rel_l2"], GATES["actions_model_rel_l2"], False))
    del ov_model, wrapper, head
    gc.collect()
    if not all(passed):
        raise SystemExit("Export validation failed")

    shutil.copy2(args.checkpoint / "stats.json", out_dir / "stats.json")
    processor.save_pretrained(out_dir / "processor")
    schemas = {}
    for stats_key in json.loads((args.checkpoint / "stats.json").read_text()):
        try:
            schema = get_schema(stats_key)
        except ValueError:
            continue
        schemas[stats_key] = {
            "robot_type": schema.robot_type,
            "action_mode": schema.action_mode,
            "image_mapping": schema.image_mapping,
            "feature_mapping": schema.feature_mapping,
            "action_mask": schema.action_mask.tolist(),
            "action_reorder": schema.action_reorder,
            "state_reorder": schema.state_reorder,
        }
    manifest = {
        "created_unix": time.time(),
        "license": "CC BY-NC-SA 4.0 (InternVLA-A1.5 checkpoint)",
        "openvino_version": ov.get_version(),
        "torch_version": torch.__version__,
        "validated_on": {"device": device, "precision": precision},
        "model_contract": contract,
        "profile": {
            "prefix_len": prefix_len,
            "max_cameras": max_cameras,
            "max_image_tokens": max_image_tokens,
            "image_size": ref.IMAGE_SIZE,
            "pad_token_id": pad_token_id,
        },
        "runtime": {"attention_mask_value": float(ATTENTION_MASK_VALUE), "kv_outputs": kv_names},
        "schemas": schemas,
        "gates": GATES,
        "irs": irs,
    }
    # Written last: the notebook treats an existing manifest as a finished, validated export.
    (out_dir / "export_manifest.json").write_text(json.dumps(manifest, indent=2, default=str) + "\n", encoding="utf-8")
    print(f"\nWrote {out_dir}; all validation gates passed")


if __name__ == "__main__":
    main()
