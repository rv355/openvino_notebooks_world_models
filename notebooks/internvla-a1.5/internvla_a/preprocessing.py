"""Torch-free reimplementation of the InternVLA-A1.5 eval transform.

Covers ``ResizeImagesWithPad -> RemapImageKey -> Normalize(state) -> InternVLAA15ChatProcessor(mode=eval)
-> PadStateAndAction -> ReorderStateAction``, Qwen2-VL image processing, Qwen3.5 mRoPE indexing and
action post-processing. Imports only numpy, tokenizers and jinja2.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from jinja2.ext import loopcontrols
from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer

# lerobot.transforms.constants.SYSTEM_MESSAGE
SYSTEM_MESSAGE = "You are a helpful physical assistant."
STATE_KEY = "observation.state"
ACTION_KEY = "action"
NORM_EPS = np.float32(1e-6)
NUM_IMAGE_SLOTS = 3


def _bilinear_axis(in_size: int, out_size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """torch upsample_bilinear2d(align_corners=False) source indices and lambdas for one axis."""
    scale = np.float32(in_size / out_size)
    src = scale * (np.arange(out_size, dtype=np.float32) + np.float32(0.5)) - np.float32(0.5)
    src = np.maximum(src, np.float32(0.0))
    i0 = src.astype(np.int64)
    lam1 = (src - i0.astype(np.float32)).astype(np.float32)
    i1 = np.where(i0 < in_size - 1, i0 + 1, i0)
    return i0, i1, (np.float32(1.0) - lam1).astype(np.float32), lam1


def resize_bilinear(image: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """[C, H, W] float32, no antialias (F.interpolate bilinear, align_corners=False)."""
    h0, h1, lh0, lh1 = _bilinear_axis(image.shape[1], out_h)
    w0, w1, lw0, lw1 = _bilinear_axis(image.shape[2], out_w)
    rows0, rows1 = image[:, h0], image[:, h1]
    top = lw0 * rows0[:, :, w0] + lw1 * rows0[:, :, w1]
    bottom = lw0 * rows1[:, :, w0] + lw1 * rows1[:, :, w1]
    return (lh0[:, None] * top + lh1[:, None] * bottom).astype(np.float32)


def resize_with_pad(image: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    """lerobot.transforms.utils.resize_with_pad for a [3, H, W] float32 image in [0, 1]."""
    _, height, width = image.shape
    if (height, width) == (target_h, target_w):
        return image
    scale = min(target_h / height, target_w / width)
    new_h, new_w = int(round(height * scale)), int(round(width * scale))
    resized = resize_bilinear(image, new_h, new_w)
    pad_top = (target_h - new_h) // 2
    pad_left = (target_w - new_w) // 2
    padded = np.pad(resized, ((0, 0), (pad_top, target_h - new_h - pad_top), (pad_left, target_w - new_w - pad_left)))
    return np.clip(padded, 0.0, 1.0).astype(np.float32)


def _aa_bicubic_weights(in_size: int, out_size: int) -> np.ndarray:
    """Dense [out, in] weights of torch's antialiased bicubic (PIL-style, a=-0.5)."""
    scale = in_size / out_size
    support = 2.0 * scale if scale >= 1.0 else 2.0
    invscale = 1.0 / scale if scale >= 1.0 else 1.0

    def cubic(x: np.ndarray) -> np.ndarray:
        a = -0.5
        x = np.abs(x)
        return np.where(
            x < 1.0,
            ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0,
            np.where(x < 2.0, (((x - 5.0) * x + 8.0) * x - 4.0) * a, 0.0),
        )

    weights = np.zeros((out_size, in_size), dtype=np.float64)
    for i in range(out_size):
        center = scale * (i + 0.5)
        xmin = max(int(center - support + 0.5), 0)
        xmax = min(int(center + support + 0.5), in_size)
        taps = cubic((np.arange(xmin, xmax) - center + 0.5) * invscale)
        total = taps.sum()
        weights[i, xmin:xmax] = taps / total if total != 0.0 else taps
    return weights.astype(np.float32)


def resize_bicubic_aa(image: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """[C, H, W] float32 -> torchvision resize(BICUBIC, antialias=True); float input is not clamped."""
    wh = _aa_bicubic_weights(image.shape[1], out_h)
    ww = _aa_bicubic_weights(image.shape[2], out_w)
    horizontal = np.einsum("chw,ow->cho", image, ww, optimize=True)
    return np.einsum("oh,chw->cow", wh, horizontal, optimize=True).astype(np.float32)


def smart_resize(height: int, width: int, factor: int, min_pixels: int, max_pixels: int) -> tuple[int, int]:
    h_bar = round(height / factor) * factor
    w_bar = round(width / factor) * factor
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar


class Qwen2VLImageProcessor:
    """Qwen2VLImageProcessorFast._preprocess for one [3, H, W] float image (do_rescale=False)."""

    def __init__(self, config: dict[str, Any]):
        self.patch_size = int(config["patch_size"])
        self.temporal_patch_size = int(config["temporal_patch_size"])
        self.merge_size = int(config["merge_size"])
        self.min_pixels = int(config["size"]["shortest_edge"])
        self.max_pixels = int(config["size"]["longest_edge"])
        self.mean = np.asarray(config["image_mean"], dtype=np.float32)[:, None, None]
        self.std = np.asarray(config["image_std"], dtype=np.float32)[:, None, None]
        if int(config.get("resample", 3)) != 3 or not config.get("do_normalize", True):
            raise ValueError("Only bicubic resize with normalization is implemented")

    def __call__(self, image: np.ndarray) -> tuple[np.ndarray, list[int]]:
        channels, height, width = image.shape
        out_h, out_w = smart_resize(height, width, self.patch_size * self.merge_size, self.min_pixels, self.max_pixels)
        if (out_h, out_w) != (height, width):
            image = resize_bicubic_aa(image, out_h, out_w)
        image = ((image - self.mean) / self.std).astype(np.float32)
        frames = np.repeat(image[None], self.temporal_patch_size, axis=0)  # [T, C, H, W]
        gh, gw, m, p = out_h // self.patch_size, out_w // self.patch_size, self.merge_size, self.patch_size
        patches = frames.reshape(1, self.temporal_patch_size, channels, gh // m, m, p, gw // m, m, p)
        patches = patches.transpose(0, 3, 6, 4, 7, 2, 1, 5, 8)
        flat = patches.reshape(gh * gw, channels * self.temporal_patch_size * p * p)
        return np.ascontiguousarray(flat, dtype=np.float32), [1, gh, gw]


def _raise_exception(message: str):
    raise ValueError(message)


class ChatTokenizer:
    def __init__(self, processor_dir: Path):
        self.tokenizer = Tokenizer.from_file(str(processor_dir / "tokenizer.json"))
        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[loopcontrols])
        env.filters["tojson"] = lambda x, **kw: json.dumps(x, ensure_ascii=False, **kw)
        env.globals["raise_exception"] = _raise_exception
        env.globals["strftime_now"] = lambda fmt: time.strftime(fmt)
        self.template = env.from_string((processor_dir / "chat_template.jinja").read_text())
        self.image_token = "<|image_pad|>"
        self.image_token_id = self.tokenizer.token_to_id(self.image_token)
        self.vision_start_token_id = self.tokenizer.token_to_id("<|vision_start|>")
        self.vision_end_token_id = self.tokenizer.token_to_id("<|vision_end|>")

    def encode(self, user_text: str, image_token_counts: list[int]) -> tuple[np.ndarray, str]:
        content = [{"type": "image"} for _ in image_token_counts] + [{"type": "text", "text": user_text}]
        messages = [{"role": "system", "content": SYSTEM_MESSAGE}, {"role": "user", "content": content}]
        text = self.template.render(messages=messages, tools=None, documents=None, add_generation_prompt=True)
        parts = text.split(self.image_token)
        if len(parts) - 1 != len(image_token_counts):
            raise ValueError(f"Template produced {len(parts) - 1} image placeholders for {len(image_token_counts)} images")
        expanded = parts[0]
        for count, part in zip(image_token_counts, parts[1:]):
            expanded += self.image_token * count + part
        ids = np.asarray(self.tokenizer.encode(expanded).ids, dtype=np.int64)
        return ids, text


def rope_index(
    input_ids: np.ndarray,
    attention_mask: np.ndarray,
    image_grid_thw: list[list[int]],
    image_token_id: int,
    vision_start_token_id: int,
    spatial_merge_size: int,
) -> np.ndarray:
    """Qwen3_5Model.get_rope_index for one sequence of images (no video) -> [3, 1, L]."""
    position_ids = np.zeros((3, 1, input_ids.shape[0]), dtype=np.int64)
    valid = attention_mask == 1
    tokens = input_ids[valid].tolist()
    starts = [i for i, t in enumerate(tokens) if t == vision_start_token_id]
    image_nums = sum(1 for i in starts if i + 1 < len(tokens) and tokens[i + 1] == image_token_id)
    pieces: list[np.ndarray] = []
    st = 0
    for image_index in range(image_nums):
        ed = tokens.index(image_token_id, st)
        t, h, w = image_grid_thw[image_index]
        gt, gh, gw = t, h // spatial_merge_size, w // spatial_merge_size
        text_len = ed - st
        st_idx = pieces[-1].max() + 1 if pieces else 0
        pieces.append(np.broadcast_to(np.arange(text_len), (3, text_len)) + st_idx)
        t_index = np.repeat(np.arange(gt), gh * gw)
        h_index = np.tile(np.repeat(np.arange(gh), gw), gt)
        w_index = np.tile(np.arange(gw), gt * gh)
        pieces.append(np.stack([t_index, h_index, w_index]) + text_len + st_idx)
        st = ed + gt * gh * gw
    if st < len(tokens):
        st_idx = pieces[-1].max() + 1 if pieces else 0
        text_len = len(tokens) - st
        pieces.append(np.broadcast_to(np.arange(text_len), (3, text_len)) + st_idx)
    position_ids[:, 0, valid] = np.concatenate(pieces, axis=1)
    return position_ids


def concat_stats(stats: dict, keys: list[str]) -> dict[str, np.ndarray]:
    return {name: np.concatenate([np.asarray(stats[k][name], dtype=np.float32).reshape(-1) for k in keys]) for name in ("mean", "std", "min", "max")}


@dataclass
class Processed:
    pixel_values: list[np.ndarray]
    image_grid_thw: list[list[int]]
    input_ids: np.ndarray
    attention_mask: np.ndarray
    fast_token_mask: np.ndarray
    position_ids: np.ndarray
    prompt: str
    state_tokens: list[int] = field(default_factory=list)


class A15Assets:
    def __init__(self, model_dir: Path):
        self.model_dir = Path(model_dir)
        self.manifest = json.loads((self.model_dir / "export_manifest.json").read_text())
        self.stats = json.loads((self.model_dir / "stats.json").read_text())
        processor_dir = self.model_dir / "processor"
        self.processor_config = json.loads((processor_dir / "processor_config.json").read_text())
        self.chat = ChatTokenizer(processor_dir)
        self.image_processor = Qwen2VLImageProcessor(self.processor_config["image_processor"])
        self.contract = self.manifest["model_contract"]
        self.profile = self.manifest["profile"]
        if self.chat.image_token_id != self.contract["image_token_id"]:
            raise ValueError("Tokenizer image token id does not match the exported model")


class Transform:
    """Raw cameras + raw state -> model inputs, for one robot schema (eval mode, no FAST tokens)."""

    def __init__(self, assets: A15Assets, stats_key: str, action_mode: str):
        if action_mode not in ("abs", "delta"):
            raise ValueError(f"action_mode must be abs or delta, got {action_mode}")
        self.assets = assets
        self.schema = assets.manifest["schemas"][stats_key]
        self.action_mode = action_mode
        robot_stats = assets.stats[stats_key]
        self.robot_stats = robot_stats
        self.state_stat = concat_stats(robot_stats, self.schema["feature_mapping"][STATE_KEY])
        self.action_stat = concat_stats(robot_stats, self.schema["feature_mapping"][ACTION_KEY])
        self.action_dim = int(self.action_stat["mean"].shape[0])
        self.camera_keys = list(self.schema["image_mapping"].keys())
        self.camera_slots = {k: int(v.rsplit("image", 1)[1]) for k, v in self.schema["image_mapping"].items()}
        mask = self.schema["action_mask"]
        self.delta_mask = np.asarray(mask, dtype=bool) if mask else np.ones(self.action_dim, dtype=bool)
        self.max_state_dim = int(assets.contract["max_state_dim"])
        self.image_size = int(assets.profile["image_size"])

    def state_string(self, normalized_state: np.ndarray) -> tuple[str, list[int]]:
        padded = np.pad(normalized_state, (0, max(0, self.max_state_dim - normalized_state.shape[0])))
        discretized = np.digitize(padded / 3, bins=np.linspace(-1, 1, 257)[:-1]) - 1
        return "State: " + " ".join(map(str, discretized)), discretized.tolist()

    def __call__(self, images: dict[str, np.ndarray], raw_state: np.ndarray, instruction: str) -> Processed:
        raw_state = np.asarray(raw_state, dtype=np.float32).reshape(-1)
        if raw_state.shape != self.state_stat["mean"].shape:
            raise ValueError(f"State dim {raw_state.shape} != stats {self.state_stat['mean'].shape}")
        valid_slots = sorted(self.camera_slots[k] for k in self.camera_keys)
        slot_to_key = {self.camera_slots[k]: k for k in self.camera_keys}

        pixel_values, grids = [], []
        for slot in valid_slots:
            image = np.asarray(images[slot_to_key[slot]])
            if image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 3:
                raise ValueError(f"Camera {slot_to_key[slot]} must be uint8 HWC RGB, got {image.dtype} {image.shape}")
            chw = image.transpose(2, 0, 1).astype(np.float32) / np.float32(255.0)
            chw = resize_with_pad(chw, self.image_size, self.image_size)
            patches, grid = self.assets.image_processor(chw)
            pixel_values.append(patches)
            grids.append(grid)

        state = ((raw_state - self.state_stat["mean"]) / (self.state_stat["std"] + NORM_EPS)).astype(np.float32)
        state_text, state_tokens = self.state_string(state)
        user_text = f"Task: {instruction}; Control Mode: <{self.schema['action_mode']}>; {state_text}; Output: <Subtask, Action>"
        merge = int(self.assets.contract["spatial_merge_size"])
        counts = [t * h * w // (merge * merge) for t, h, w in grids]
        input_ids, prompt = self.assets.chat.encode(user_text, counts)
        attention_mask = np.ones_like(input_ids)

        chat = self.assets.chat
        vs_pos = np.flatnonzero(input_ids == chat.vision_start_token_id)
        ve_pos = np.flatnonzero(input_ids == chat.vision_end_token_id)
        # Reference quirk: the i-th vision block is compared against slot index i.
        for i in range(min(NUM_IMAGE_SLOTS, len(vs_pos), len(ve_pos))):
            if i not in valid_slots:
                attention_mask[vs_pos[i] : ve_pos[i] + 1] = 0

        position_ids = rope_index(input_ids, attention_mask, grids, chat.image_token_id, chat.vision_start_token_id, merge)
        return Processed(
            pixel_values=pixel_values,
            image_grid_thw=grids,
            input_ids=input_ids[None],
            attention_mask=attention_mask[None],
            fast_token_mask=np.zeros((1, input_ids.shape[0]), dtype=bool),
            position_ids=position_ids,
            prompt=prompt,
            state_tokens=state_tokens,
        )

    def postprocess(self, actions: np.ndarray, raw_state: np.ndarray) -> np.ndarray:
        """Policy actions [T, 32] (normalized, reordered) -> robot actions [T, action_dim]."""
        actions = np.asarray(actions, dtype=np.float32)
        if self.schema["action_reorder"]:
            source = np.zeros((actions.shape[0], self.action_dim), dtype=np.float32)
            for src_start, src_end, dst_start, dst_end in self.schema["action_reorder"]:
                source[:, src_start:src_end] = actions[:, dst_start:dst_end]
        else:
            source = actions[:, : self.action_dim].copy()
        source = source * (self.action_stat["std"] + NORM_EPS) + self.action_stat["mean"]
        if self.action_mode == "delta":
            source = source + np.where(self.delta_mask, np.asarray(raw_state, dtype=np.float32), np.float32(0.0))[None]
        return source.astype(np.float32)

    def gripper_dims(self) -> list[int]:
        dims, offset = [], 0
        for key in self.schema["feature_mapping"][ACTION_KEY]:
            size = len(self.robot_stats[key]["mean"])
            if "gripper" in key:
                dims.extend(range(offset, offset + size))
            offset += size
        return dims
