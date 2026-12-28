"""OpenVINO runtime for the exported InternVLA-A1.5 IRs and a policy with reference queue semantics."""

from __future__ import annotations

import time
from collections import deque
from pathlib import Path

import numpy as np
import openvino as ov

from .orchestration import (
    euler_times,
    pack_image_embeds,
    pad_prefix,
    split_suffix_bias,
    suffix_attention_bias,
    suffix_position_ids,
    time_embedding,
)
from .preprocessing import A15Assets, Processed, Transform


class A15OpenVINORuntime:
    """Vision encoder (compiled per camera count on first use), prefix encoder and action head.

    The prefix K/V outputs are bound to the action-head inputs, so on a GPU they stay in device memory.
    """

    def __init__(self, assets: A15Assets, device: str, precision: str, cache_dir: Path | None = None):
        self.assets = assets
        self.core = ov.Core()
        if cache_dir is not None:
            self.core.set_property({"CACHE_DIR": str(cache_dir)})
        self.device = device
        self.config = {"INFERENCE_PRECISION_HINT": precision}
        self.compile_seconds: dict[str, float] = {}
        self.compiled: dict[str, ov.CompiledModel] = {}
        self.requests: dict[str, ov.InferRequest] = {}
        self.vision = self.core.read_model(assets.model_dir / "vision_encoder.xml")
        for name in ("prefix_encoder", "action_head"):
            self._compile(name, assets.model_dir / f"{name}.xml")
        self.kv_names = list(assets.manifest["runtime"]["kv_outputs"])
        self.prefix_len = int(assets.profile["prefix_len"])
        self.max_image_tokens = int(assets.profile["max_image_tokens"])
        self.pad_token_id = int(assets.profile["pad_token_id"])
        self.num_learnable = int(assets.contract["num_learnable_tokens"])
        self.chunk_size = int(assets.contract["chunk_size"])
        self.max_action_dim = int(assets.contract["max_action_dim"])
        self.output_action_dim = int(assets.contract["output_action_dim"])
        periods = (float(assets.contract["min_period"]), float(assets.contract["max_period"]))
        times = euler_times(int(assets.contract["num_inference_steps"]))
        self.time_embs = time_embedding(times, int(assets.contract["expert_hidden_size"]), *periods)
        self._bind("prefix_encoder", "action_head", self.kv_names)

    def _compile(self, name: str, model: ov.Model | Path) -> None:
        start = time.perf_counter()
        self.compiled[name] = self.core.compile_model(model, self.device, self.config)
        self.requests[name] = self.compiled[name].create_infer_request()
        self.compile_seconds[name] = time.perf_counter() - start

    def _bind(self, producer: str, consumer: str, names: list[str]) -> None:
        """Share one buffer between a producer output and a consumer input; on GPU it stays in device memory."""
        context = self.core.get_default_context(self.device) if self.device.upper().startswith("GPU") else None
        for name in names:
            port = self.compiled[producer].output(name)
            if context is not None:
                tensor = context.create_tensor(port.get_element_type(), port.get_shape(), {})
            else:
                tensor = ov.Tensor(port.get_element_type(), port.get_shape())
            self.requests[producer].set_tensor(name, tensor)
            self.requests[consumer].set_tensor(name, tensor)

    @staticmethod
    def _run(request: ov.InferRequest) -> None:
        # infer() would read every output back into a results dict, which device-resident outputs cannot serve.
        request.start_async()
        request.wait()

    def encode_images(self, pixel_values: list[np.ndarray]) -> list[np.ndarray]:
        """All cameras of a chunk in one call; returns per-camera image embeddings."""
        name = f"vision_encoder_{len(pixel_values)}"
        if name not in self.requests:
            if len(pixel_values) > int(self.assets.profile["max_cameras"]):
                raise ValueError(f"{len(pixel_values)} cameras exceed the exported maximum")
            # One IR, compiled at each concrete camera count (the Arc plugin has miscompiled dynamic shapes).
            model = self.vision.clone()
            patches, channels = (d.get_length() for d in list(model.input(0).get_partial_shape())[1:])
            model.reshape({"pixel_values": ov.PartialShape([len(pixel_values), patches, channels])})
            self._compile(name, model)
        request = self.requests[name]
        request.get_tensor("pixel_values").data[...] = np.stack(pixel_values)
        self._run(request)
        return np.split(request.get_output_tensor(0).data.copy(), len(pixel_values))

    def encode_prefix(self, processed: Processed, image_embeds: list[np.ndarray]) -> dict[str, np.ndarray]:
        padded = pad_prefix(
            processed.input_ids,
            processed.attention_mask,
            processed.position_ids,
            processed.fast_token_mask,
            self.prefix_len,
            self.pad_token_id,
        )
        request = self.requests["prefix_encoder"]
        request.get_tensor("input_ids").data[...] = padded["input_ids"]
        request.get_tensor("image_embeds").data[...] = pack_image_embeds(image_embeds, self.max_image_tokens)
        request.get_tensor("attention_mask").data[...] = padded["attention_mask"]
        request.get_tensor("position_ids").data[...] = padded["position_ids"]
        self._run(request)
        return padded

    def suffix_inputs(self, padded: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Attention biases and mRoPE positions of the learnable and action tokens."""
        bias = suffix_attention_bias(padded["attention_mask"], padded["fast_token_mask"], self.num_learnable, self.chunk_size)
        learnable_bias, action_bias = split_suffix_bias(bias, self.prefix_len, self.num_learnable)
        positions = suffix_position_ids(padded["position_ids"], self.num_learnable + self.chunk_size)
        return {
            "learnable_attn_bias": learnable_bias,
            "learnable_position_ids": np.ascontiguousarray(positions[:, :, : self.num_learnable]),
            "action_attn_bias": action_bias,
            "action_position_ids": np.ascontiguousarray(positions[:, :, self.num_learnable :]),
        }

    def sample(self, padded: dict[str, np.ndarray], noise: np.ndarray) -> np.ndarray:
        """Learnable tokens and all Euler steps in one action-head call, reading the bound prefix K/V."""
        request = self.requests["action_head"]
        for name, value in {"noise": noise, "time_embs": self.time_embs, **self.suffix_inputs(padded)}.items():
            request.get_tensor(name).data[...] = value
        self._run(request)
        return request.get_output_tensor(0).data.copy()

    def predict_action_chunk(self, processed: Processed, noise: np.ndarray, timings: dict[str, float] | None = None) -> np.ndarray:
        """Returns the ``sample_actions`` output [1, chunk, max_action_dim] (normalized, before slicing)."""
        t0 = time.perf_counter()
        image_embeds = self.encode_images(processed.pixel_values)
        t1 = time.perf_counter()
        padded = self.encode_prefix(processed, image_embeds)
        t2 = time.perf_counter()
        actions = self.sample(padded, noise)
        t3 = time.perf_counter()
        if timings is not None:
            timings.update({"vision": t1 - t0, "prefix": t2 - t1, "action_head": t3 - t2})
        return actions


class InternVLAA15OVPolicy:
    """``reset`` / ``select_action`` with the reference queue semantics: one model call per action chunk."""

    def __init__(self, runtime: A15OpenVINORuntime, transform: Transform, n_action_steps: int | None = None, seed: int = 0):
        self.runtime = runtime
        self.transform = transform
        self.n_action_steps = int(n_action_steps or runtime.assets.contract["n_action_steps"])
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self) -> None:
        self._queue: deque[np.ndarray] = deque(maxlen=self.n_action_steps)

    def select_action(self, images: dict[str, np.ndarray], raw_state: np.ndarray, instruction: str, noise: np.ndarray | None = None) -> np.ndarray:
        """Returns one post-processed robot action [action_dim]; runs the model when the queue is empty."""
        if not self._queue:
            processed = self.transform(images, raw_state, instruction)
            if noise is None:
                noise = self.rng.standard_normal((1, self.runtime.chunk_size, self.runtime.max_action_dim)).astype(np.float32)
            actions = self.runtime.predict_action_chunk(processed, noise)
            chunk = actions[0, : self.n_action_steps, : self.runtime.output_action_dim]
            self._queue.extend(self.transform.postprocess(chunk, raw_state))
        return self._queue.popleft()
