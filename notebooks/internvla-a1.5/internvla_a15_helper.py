"""Helpers for the InternVLA-A1.5 notebook: sample observation, PyTorch reference, plotting.

Only ``generate_reference`` needs PyTorch and the reference code; it imports them when called.
"""

from __future__ import annotations

import gc
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from internvla_a.preprocessing import concat_stats

# The sample robot: a Franka arm with a head and a wrist camera, 7 joint positions + gripper.
ROBOT = {
    "robot_type": "franka",
    "stats_key": "Franka",
    "action_mode": "delta",
    "camera_keys": ["images.rgb.head", "images.rgb.hand"],
    "state_keys": ["states.joint.position", "states.gripper.position"],
}
IMAGE_HW = (480, 640)
CHUNK_SIZE, MAX_ACTION_DIM = 50, 32


def cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def rel_l2(reference: np.ndarray, candidate: np.ndarray) -> float:
    reference = np.asarray(reference, np.float64)
    return float(np.linalg.norm(np.asarray(candidate, np.float64) - reference) / np.linalg.norm(reference))


def synthetic_image(rng: np.random.Generator, height: int, width: int) -> np.ndarray:
    """A tabletop-like uint8 RGB image: a gradient wall, a table band and a few colored boxes and discs."""
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    mix = rng.uniform(0.2, 0.8)
    t = (mix * xx / width + (1 - mix) * yy / height)[..., None]
    top, bottom = rng.uniform(40, 220, size=(2, 3))
    image = top * (1 - t) + bottom * t
    table_row = int(height * rng.uniform(0.55, 0.7))
    image[table_row:] = rng.uniform(60, 180, size=3)
    for _ in range(int(rng.integers(3, 7))):
        color = rng.uniform(0, 255, size=3)
        cy, cx = rng.uniform(0.2, 0.9) * height, rng.uniform(0.1, 0.9) * width
        ry, rx = rng.uniform(0.04, 0.15) * height, rng.uniform(0.04, 0.15) * width
        if rng.random() < 0.5:
            mask = (np.abs(yy - cy) < ry) & (np.abs(xx - cx) < rx)
        else:
            mask = ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 < 1.0
        image[mask] = color
    image += rng.normal(0.0, 4.0, size=image.shape)
    return np.clip(np.rint(image), 0, 255).astype(np.uint8)


def make_sample_observation(stats_path: Path, instruction: str, seed: int = 0) -> dict:
    """Seeded camera images, a robot state within the dataset statistics and the initial action noise."""
    rng = np.random.default_rng(seed)
    stats = json.loads(Path(stats_path).read_text())[ROBOT["stats_key"]]
    state_stat = concat_stats(stats, ROBOT["state_keys"])
    images = {key: synthetic_image(rng, *IMAGE_HW) for key in ROBOT["camera_keys"]}
    raw_state = state_stat["mean"] + 0.5 * state_stat["std"] * rng.standard_normal(state_stat["mean"].shape)
    raw_state = np.clip(raw_state, state_stat["min"], state_stat["max"]).astype(np.float32)
    noise = rng.standard_normal((1, CHUNK_SIZE, MAX_ACTION_DIM)).astype(np.float32)
    return {**ROBOT, "instruction": instruction, "images": images, "raw_state": raw_state, "noise": noise}


def generate_reference(reference_dir: Path, checkpoint_dir: Path, vlm_dir: Path, sample: dict) -> None:
    """Run the upstream PyTorch policy (FP32, CPU) on ``sample`` and save its boundary tensors.

    The observation goes through the upstream eval transform and ``select_action()`` with the given initial
    noise injected; the vision and prefix boundaries are recomputed with the reference modules.
    """
    import torch

    from internvla_a import reference as ref
    from internvla_a.export_modules import Reference
    from lerobot.dataset_schemas import get_schema
    from lerobot.utils.constants import OBS_PREFIX, OBS_STR

    stats = json.loads((checkpoint_dir / "stats.json").read_text())
    schema = get_schema(sample["robot_type"])
    if list(schema.image_mapping) != sample["camera_keys"] or schema.get_state_keys() != sample["state_keys"]:
        raise ValueError(f"Sample cameras/state do not match the {sample['robot_type']} schema")
    policy = ref.load_policy(checkpoint_dir, vlm_dir)
    model = policy.model
    pipeline = ref.ReferencePipeline(schema, sample["stats_key"], sample["action_mode"], stats, policy.config, str(vlm_dir))
    processed = pipeline.preprocess(sample["images"], sample["raw_state"], sample["instruction"])
    batch = {k: v.unsqueeze(0) if isinstance(v, torch.Tensor) else [v] for k, v in processed.items() if isinstance(v, (torch.Tensor, str))}

    captured = []
    original_sample_actions = model.sample_actions

    def recording_sample_actions(*args, **kwargs):
        result = original_sample_actions(*args, **kwargs)
        captured.append(result.detach().float().clone())
        return result

    model.sample_noise = lambda shape, device: torch.from_numpy(sample["noise"]).reshape(shape).to(device)
    model.sample_actions = recording_sample_actions
    try:
        policy.reset()
        with torch.no_grad():
            queue = torch.stack([policy.select_action(batch)[0] for _ in range(policy.config.n_action_steps)])
    finally:
        del model.sample_noise, model.sample_actions
    if len(captured) != 1:
        raise RuntimeError(f"Expected one action-chunk prediction, got {len(captured)}")

    ids = batch[f"{OBS_PREFIX}input_ids"]
    grid = batch[f"{OBS_PREFIX}image_grid_thw"]
    position_ids, _ = model.get_position_ids(ids, grid, batch[f"{OBS_PREFIX}attention_mask"].bool())
    arrays = {
        "raw_state": sample["raw_state"],
        "pixel_values": processed[f"{OBS_STR}.pixel_values"].unsqueeze(0).numpy(),
        "image_grid_thw": grid.numpy(),
        "input_ids": ids.numpy(),
        "attention_mask": batch[f"{OBS_PREFIX}attention_mask"].numpy(),
        "fast_token_mask": model._compute_fast_token_mask(ids, batch.get(f"{OBS_PREFIX}fast_token_mask")).numpy(),
        "position_ids": position_ids.numpy(),
        "initial_noise": sample["noise"],
        "actions_model": captured[0].numpy(),
        "actions": pipeline.postprocess(queue, sample["raw_state"]),
    }
    reference = Reference(policy)
    arrays["image_embeds"] = reference.image_embeds(arrays)
    kv = reference.prefix(arrays)

    reference_dir.mkdir(parents=True, exist_ok=True)
    for name, value in arrays.items():
        np.save(reference_dir / f"{name}.npy", value)
    np.savez(reference_dir / "prefix_kv.npz", **{f"{kind}_{i}": pair[k] for i, pair in kv.items() for k, kind in enumerate(("key", "value"))})
    prompt = pipeline.processor.processor.tokenizer.decode(ids[0])
    (reference_dir / "prompt.txt").write_text(prompt, encoding="utf-8")
    del policy, model, reference
    gc.collect()


def action_names(transform) -> list[str]:
    """Readable names of the post-processed action dimensions, e.g. ``joint.position[0]``."""
    names = []
    for key in transform.schema["feature_mapping"]["action"]:
        size = len(transform.robot_stats[key]["mean"])
        short = key.split(".", 1)[1]
        names += [f"{short}[{i}]" for i in range(size)] if size > 1 else [short]
    return names


def condensed_prompt(prompt: str, image_tokens: int) -> str:
    """The chat prompt with each camera's image placeholder shown with the number of tokens it expands to."""
    token = "<|image_pad|>"
    return prompt.replace(token, f"{token} x {image_tokens}")


def plot_observation(sample: dict) -> None:
    fig, axes = plt.subplots(1, len(sample["images"]), figsize=(5 * len(sample["images"]), 3.4))
    for ax, (key, image) in zip(np.atleast_1d(axes), sample["images"].items()):
        ax.imshow(image)
        ax.set_title(key)
        ax.axis("off")
    plt.tight_layout()
    plt.show()


def plot_action_chunk(actions: np.ndarray, raw_state: np.ndarray, names: list[str], reference: np.ndarray | None = None) -> None:
    """One panel per action dimension: the predicted target positions over the chunk and the current state."""
    cols = 4
    rows = int(np.ceil(actions.shape[1] / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.6 * cols, 2.4 * rows), sharex=True, squeeze=False)
    steps = np.arange(actions.shape[0])
    for dim, ax in enumerate(axes.ravel()):
        if dim >= actions.shape[1]:
            ax.axis("off")
            continue
        ax.axhline(raw_state[dim], color="gray", linestyle=":", label="current state")
        if reference is not None:
            ax.plot(steps, reference[:, dim], color="tab:orange", linewidth=3, alpha=0.5, label="PyTorch")
        ax.plot(steps, actions[:, dim], color="tab:blue", linewidth=1.2, label="OpenVINO")
        ax.set_title(names[dim], fontsize=9)
    for ax in axes[-1]:
        ax.set_xlabel("action step")
    axes[0, 0].legend(fontsize=7)
    plt.tight_layout()
    plt.show()
