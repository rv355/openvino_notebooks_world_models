"""NumPy-only orchestration shared by export validation and the standalone OpenVINO runtime.

These reproduce the tensor plumbing of ``InternVLAA15.sample_actions`` / ``denoise_step`` without
torch: prefix right-padding, suffix attention bias, suffix mRoPE positions and the Euler timesteps.
"""

from __future__ import annotations

import numpy as np

# lerobot.utils.constants.OPENPI_ATTENTION_MASK_VALUE as stored in float32.
ATTENTION_MASK_VALUE = np.float32(-2.3819763e38)


def pad_prefix(
    input_ids: np.ndarray,
    attention_mask: np.ndarray,
    position_ids: np.ndarray,
    fast_token_mask: np.ndarray,
    prefix_len: int,
    pad_token_id: int,
) -> dict[str, np.ndarray]:
    """Right-pad a [1, L] prompt to the static prefix length of the exported IRs.

    Right padding is exact: prefix attention is causal, Gated DeltaNet is causal, and padded
    columns are blocked in the suffix bias, so valid-position K/V and actions are unchanged.
    """
    length = input_ids.shape[-1]
    if length > prefix_len:
        raise ValueError(f"Prompt length {length} exceeds the exported prefix length {prefix_len}")
    pad = prefix_len - length
    return {
        "input_ids": np.pad(input_ids.astype(np.int64), ((0, 0), (0, pad)), constant_values=pad_token_id),
        "attention_mask": np.pad(attention_mask.astype(np.int64), ((0, 0), (0, pad))),
        "position_ids": np.pad(position_ids.astype(np.int64), ((0, 0), (0, 0), (0, pad))),
        "fast_token_mask": np.pad(fast_token_mask.astype(bool), ((0, 0), (0, pad))),
        "valid_len": np.int64(length),
    }


def pack_image_embeds(image_embeds: list[np.ndarray], max_image_tokens: int) -> np.ndarray:
    packed = np.concatenate(image_embeds, axis=0).astype(np.float32)
    if packed.shape[0] > max_image_tokens:
        raise ValueError(f"{packed.shape[0]} image tokens exceed the exported slot count {max_image_tokens}")
    return np.pad(packed, ((0, max_image_tokens - packed.shape[0]), (0, 0)))


def suffix_attention_bias(attention_mask: np.ndarray, fast_token_mask: np.ndarray, num_learnable: int, chunk_size: int) -> np.ndarray:
    """[1, 1, S, L + S] additive bias: learnable block -> prefix + learnable; action block -> all."""
    prefix_allowed = attention_mask[0].astype(bool) & ~fast_token_mask[0].astype(bool)
    suffix_len = num_learnable + chunk_size
    block = np.r_[np.zeros(num_learnable, dtype=np.int64), np.ones(chunk_size, dtype=np.int64)]
    allowed = np.concatenate(
        [np.broadcast_to(prefix_allowed, (suffix_len, prefix_allowed.shape[0])), block[None, :] <= block[:, None]],
        axis=1,
    )
    return np.where(allowed, np.float32(0.0), ATTENTION_MASK_VALUE).astype(np.float32)[None, None]


def split_suffix_bias(bias: np.ndarray, prefix_len: int, num_learnable: int) -> tuple[np.ndarray, np.ndarray]:
    """Learnable rows over [prefix, learnable] keys and action rows over all keys."""
    learnable = np.ascontiguousarray(bias[:, :, :num_learnable, : prefix_len + num_learnable])
    action = np.ascontiguousarray(bias[:, :, num_learnable:, :])
    return learnable, action


def suffix_position_ids(position_ids: np.ndarray, suffix_len: int) -> np.ndarray:
    """``max(prefix_position_ids) + [1..S]`` on all three mRoPE axes -> [3, 1, S]."""
    max_pos = position_ids.max(axis=-1, keepdims=True)
    return (max_pos + np.arange(1, suffix_len + 1, dtype=np.int64)[None, None, :]).astype(np.int64)


def time_embedding(timestep: np.ndarray, width: int, min_period: float, max_period: float) -> np.ndarray:
    """``create_sinusoidal_pos_embedding`` in float64, cast to float32 -> [B, width].

    Computed on the host: angles reach 2*pi/min_period ~ 1571 rad, which FP16 cannot resolve.
    """
    fraction = np.linspace(0.0, 1.0, width // 2, dtype=np.float64)
    period = min_period * (max_period / min_period) ** fraction
    angle = (1.0 / period * 2 * np.pi)[None, :] * np.asarray(timestep, dtype=np.float32).astype(np.float64)[:, None]
    return np.concatenate([np.sin(angle), np.cos(angle)], axis=1).astype(np.float32)


def euler_times(num_steps: int) -> np.ndarray:
    """The float32 timesteps visited by the reference loop (t=1, ``time += dt`` while t >= -dt/2)."""
    dt = np.float32(-1.0 / num_steps)
    time, times = np.float32(1.0), []
    while time >= -dt / np.float32(2.0):
        times.append(time)
        time = np.float32(time + dt)
    return np.asarray(times, dtype=np.float32)


def metrics(reference: np.ndarray, candidate: np.ndarray) -> dict[str, float]:
    ref = np.asarray(reference, dtype=np.float64).ravel()
    cand = np.asarray(candidate, dtype=np.float64).ravel()
    diff = cand - ref
    ref_norm = float(np.linalg.norm(ref))
    denom = ref_norm * float(np.linalg.norm(cand))
    return {
        "max_abs": float(np.max(np.abs(diff))) if diff.size else 0.0,
        "mean_abs": float(np.mean(np.abs(diff))) if diff.size else 0.0,
        "rel_l2": float(np.linalg.norm(diff) / ref_norm) if ref_norm > 0 else float(np.linalg.norm(diff)),
        "cosine": float(np.dot(ref, cand) / denom) if denom > 0 else 1.0,
    }
