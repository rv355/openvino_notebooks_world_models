"""PyTorch reference environment: strict policy loading and the reference eval transform.

Importing this module loads the Qwen3.5 modeling file shipped with InternVLA-A1.5 in place of the one in
``transformers`` and puts the downloaded reference package (``InternVLA-A-series/src``) on ``sys.path``.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

NOTEBOOK_DIR = Path(__file__).resolve().parent.parent
REFERENCE_ROOT = NOTEBOOK_DIR / "InternVLA-A-series"
PATCHED_MODELING = REFERENCE_ROOT / "src/lerobot/policies/internvla_a1_5/transformers_replace/models/qwen3_5/modeling_qwen3_5.py"
if not PATCHED_MODELING.exists():
    raise FileNotFoundError(f"{REFERENCE_ROOT} is missing; run download_checkpoints.py first")
if str(REFERENCE_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REFERENCE_ROOT / "src"))


def _load_patched_qwen3_5():
    """InternVLA-A1.5 modifies Qwen3.5 (``transformers_replace``); an unpatched Qwen3.5 is a different model.

    Upstream copies the file into ``site-packages``. Registering it under the transformers module name before
    anything imports Qwen3.5 has the same effect without modifying the installed package.
    """
    name = "transformers.models.qwen3_5.modeling_qwen3_5"
    module = sys.modules.get(name)
    if module is None:
        import transformers.models.qwen3_5 as package

        spec = importlib.util.spec_from_file_location(name, PATCHED_MODELING)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        setattr(package, "modeling_qwen3_5", module)
    if Path(module.__file__).resolve() != PATCHED_MODELING.resolve():
        raise RuntimeError(f"{name} was imported from {module.__file__} before the InternVLA-A1.5 copy; restart the kernel")
    return module


modeling_qwen3_5 = _load_patched_qwen3_5()

import numpy as np  # noqa: E402
import safetensors.torch  # noqa: E402
import torch  # noqa: E402
from lerobot.configs.policies import PreTrainedConfig  # noqa: E402
from lerobot.policies.internvla_a1_5 import InternVLAA15Config, InternVLAA15Policy  # noqa: E402
from lerobot.policies.internvla_a1_5 import modeling_internvla_a1_5 as a15_modeling  # noqa: E402
from lerobot.policies.internvla_a1_5.transform_internvla_a1_5 import InternVLAA15ChatProcessorTransformFn  # noqa: E402
from lerobot.transforms.core import (  # noqa: E402
    NormalizeTransformFn,
    PadStateAndActionTransformFn,
    RemapImageKeyTransformFn,
    ReorderStateActionTransform,
    ResizeImagesWithPadFn,
    UnNormalizeTransformFn,
    compose,
)
from lerobot.utils.constants import ACTION, OBS_STATE  # noqa: E402

from .preprocessing import concat_stats  # noqa: E402

if a15_modeling.modeling_qwen3_5 is not modeling_qwen3_5:
    raise RuntimeError("InternVLA-A1.5 modeling imported a different qwen3_5 module")

# Keys the checkpoint may carry that an action_loss_only=True policy does not instantiate.
ALLOWED_UNEXPECTED_PREFIXES = ("model.wan_video_model.", "model.learnable_to_wan_proj.", "model._wan_grid_sizes")
ALLOWED_MISSING_PREFIXES = ("model.wan_video_model.", "model.learnable_to_wan_proj.")
IMAGE_SIZE = 224
MAX_PROMPT_LENGTH = 650


def load_policy(ckpt_dir: Path, vlm_model: Path) -> InternVLAA15Policy:
    """FP32 CPU policy, loaded strictly, with the torch Gated DeltaNet path and eager attention that are exported."""
    config = PreTrainedConfig.from_pretrained(ckpt_dir)
    if not isinstance(config, InternVLAA15Config):
        raise TypeError(f"Expected InternVLAA15Config, got {type(config)}")
    # WAN2.2 is training-only supervision; its weights are not in the checkpoint.
    config.action_loss_only = True
    config.inference_backend = "standard"
    config.inference_action_type = "fm"
    config.compile_model = False
    config.device = "cpu"
    config.dtype = "float32"
    config.vlm_model_name_or_path = str(vlm_model)

    policy = InternVLAA15Policy(config)
    state_dict = safetensors.torch.load_file(str(ckpt_dir / "model.safetensors"), device="cpu")
    missing, unexpected = policy.load_state_dict(state_dict, strict=False)
    params = dict(policy.named_parameters(remove_duplicate=False))
    vlm_prefix = "model.qwen3_5_with_expert.qwen3_5."
    embed_key = vlm_prefix + "model.language_model.embed_tokens.weight"
    tied = params[embed_key] is params[vlm_prefix + "lm_head.weight"]
    # tie_word_embeddings=true: the checkpoint stores only lm_head.weight.
    bad_missing = [k for k in missing if not k.startswith(ALLOWED_MISSING_PREFIXES) and not (k == embed_key and tied)]
    bad_unexpected = [k for k in unexpected if not k.startswith(ALLOWED_UNEXPECTED_PREFIXES)]
    if bad_missing or bad_unexpected:
        raise RuntimeError(
            f"Checkpoint does not load strictly: missing={bad_missing[:20]} ({len(bad_missing)}), " f"unexpected={bad_unexpected[:20]} ({len(bad_unexpected)})"
        )
    policy.eval()

    # Spot-check that loaded parameters equal the checkpoint (catches silent re-initialization).
    for key in (
        "model.action_out_proj.weight",
        "model.learnable_tokens",
        vlm_prefix + "lm_head.weight",
        vlm_prefix + "model.visual.patch_embed.proj.weight",
        "model.qwen3_5_with_expert.action_expert.layers.0.mlp.down_proj.weight",
    ):
        if not torch.equal(params[key].detach().float(), state_dict[key].float()):
            raise RuntimeError(f"Parameter {key} differs from the checkpoint")
    del state_dict

    gated_deltanets = [m for m in policy.modules() if isinstance(m, modeling_qwen3_5.Qwen3_5GatedDeltaNet)]
    if not all(m.chunk_gated_delta_rule is modeling_qwen3_5.torch_chunk_gated_delta_rule and m.causal_conv1d_fn is None for m in gated_deltanets):
        raise RuntimeError("The reference must run the PyTorch Gated DeltaNet path that is exported")
    # Eager attention everywhere so the reference matches the graph that will be traced.
    policy.model.qwen3_5_with_expert.qwen3_5.set_attn_implementation("eager")
    policy.model.qwen3_5_with_expert.action_expert.config._attn_implementation = "eager"
    return policy


def model_contract(policy: InternVLAA15Policy) -> dict[str, Any]:
    config = policy.config
    vlm = policy.model.qwen3_5_with_expert.qwen3_5
    text = vlm.config.text_config
    expert = policy.model.qwen3_5_with_expert.action_expert.config
    vision = vlm.config.vision_config
    contract = {
        "type": config.type,
        "chunk_size": config.chunk_size,
        "n_action_steps": config.n_action_steps,
        "max_action_dim": config.max_action_dim,
        "max_state_dim": config.max_state_dim,
        "output_action_dim": config.output_features[ACTION].shape[0],
        "num_learnable_tokens": config.num_learnable_tokens,
        "num_inference_steps": config.num_inference_steps,
        "tokenize_state": config.tokenize_state,
        "action_token_range": [config.action_token_min, config.action_token_max],
        "min_period": config.min_period,
        "max_period": config.max_period,
        "image_token_id": vlm.config.image_token_id,
        "vision_start_token_id": vlm.config.vision_start_token_id,
        "spatial_merge_size": vision.spatial_merge_size,
        "vlm_hidden_size": text.hidden_size,
        "expert_hidden_size": expert.hidden_size,
        "num_hidden_layers": text.num_hidden_layers,
        "layer_types": list(text.layer_types),
    }
    expected = {"type": "internvla_a1_5", "chunk_size": 50, "max_action_dim": 32, "num_learnable_tokens": 50, "num_inference_steps": 10, "tokenize_state": True}
    for key, value in expected.items():
        if contract[key] != value:
            raise RuntimeError(f"Unexpected config {key}={contract[key]!r}, expected {value!r}")
    if expert.num_attention_heads != text.num_attention_heads or expert.head_dim != text.head_dim:
        raise RuntimeError("Action expert head geometry differs from the VLM")
    if list(expert.layer_types) != list(text.layer_types):
        raise RuntimeError("Action expert layer types differ from the VLM")
    return contract


class ReferencePipeline:
    """Reference eval transform + action post-processing (mirrors the upstream evaluation harnesses)."""

    def __init__(self, schema, stats_key: str, action_mode: str, stats: dict, config: InternVLAA15Config, vlm_path: str):
        self.schema = schema
        self.action_mode = action_mode
        stats_for_robot = stats[stats_key]
        self.state_stat = {OBS_STATE: concat_stats(stats_for_robot, schema.get_state_keys())}
        self.action_stat = {ACTION: concat_stats(stats_for_robot, schema.get_action_keys())}
        self.action_dim = int(self.action_stat[ACTION]["mean"].shape[0])
        self.chunk_size = config.chunk_size
        self.processor = InternVLAA15ChatProcessorTransformFn(
            pretrained_model_name_or_path=vlm_path,
            max_length=MAX_PROMPT_LENGTH,
            tokenize_state=config.tokenize_state,
            max_state_dim=config.max_state_dim,
            use_fast_action_tokens=False,
            mode="eval",
            action_mode=schema.action_mode,
        )
        mapping = schema.image_mapping
        self.transform = compose(
            [
                ResizeImagesWithPadFn(height=IMAGE_SIZE, width=IMAGE_SIZE, mapping=mapping),
                RemapImageKeyTransformFn(mapping=mapping),
                NormalizeTransformFn(selected_keys=[OBS_STATE], mode="mean_std", norm_stats=self.state_stat),
                self.processor,
                PadStateAndActionTransformFn(max_state_dim=config.max_state_dim, max_action_dim=config.max_action_dim),
                ReorderStateActionTransform(action_reorder=schema.action_reorder, state_reorder=schema.state_reorder),
            ]
        )
        self.unnormalize = UnNormalizeTransformFn(selected_keys=[ACTION], mode="mean_std", norm_stats=self.action_stat)

    def preprocess(self, images: dict[str, np.ndarray], raw_state: np.ndarray, instruction: str) -> dict:
        sample: dict[str, Any] = {
            OBS_STATE: torch.from_numpy(raw_state.copy()),
            ACTION: torch.zeros(self.chunk_size, self.action_dim, dtype=torch.float32),
            "task": instruction,
        }
        for key, image in images.items():
            sample[key] = torch.from_numpy(image.copy()).permute(2, 0, 1).float() / 255.0
        return self.transform(sample)

    def postprocess(self, actions: torch.Tensor, raw_state: np.ndarray) -> np.ndarray:
        """Policy actions [T, 32] (normalized, reordered) -> robot actions [T, action_dim]."""
        actions = actions.detach().float().cpu()
        if self.schema.action_reorder:
            source = torch.zeros(actions.shape[0], self.action_dim, dtype=actions.dtype)
            for src_start, src_end, dst_start, dst_end in self.schema.action_reorder:
                source[:, src_start:src_end] = actions[:, dst_start:dst_end]
        else:
            source = actions[:, : self.action_dim].clone()
        source = self.unnormalize({ACTION: source})[ACTION]
        if self.action_mode == "delta":
            mask = self.schema.action_mask
            if mask.numel() == 0:
                mask = torch.ones(self.action_dim, dtype=torch.bool)
            source = source + torch.where(mask, torch.from_numpy(raw_state), torch.zeros(()))[None]
        return source.numpy().astype(np.float32)
