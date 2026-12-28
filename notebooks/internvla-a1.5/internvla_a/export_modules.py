"""Tensor-only PyTorch wrappers exported to OpenVINO IR, export-time graph rewrites, and the
PyTorch FP32 boundary reference used to validate them."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from lerobot.policies.internvla_a1_5.modeling_internvla_a1_5 import make_att_2d_masks

from .orchestration import ATTENTION_MASK_VALUE
from .reference import modeling_qwen3_5


class InterleavedMRoPE(nn.Module):
    """``Qwen3_5TextRotaryEmbedding`` with the interleave done by constant one-hot selection.

    The reference writes H/W frequencies into T with a strided slice assignment, which would export
    as a scatter; selecting with exact 0/1 weights is bit-identical in FP32.
    """

    def __init__(self, rotary_emb: nn.Module):
        super().__init__()
        inv_freq = rotary_emb.inv_freq.detach().float().clone()
        axis = torch.zeros(inv_freq.shape[0], dtype=torch.long)
        for dim, offset in ((1, 1), (2, 2)):
            axis[offset : rotary_emb.mrope_section[dim] * 3 : 3] = dim
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.register_buffer("axis_onehot", F.one_hot(axis, 3).T.float().contiguous(), persistent=False)
        self.scaling = float(rotary_emb.attention_scaling)

    def forward(self, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        freqs = position_ids.float()[..., None] * self.inv_freq  # [3, B, S, D/2]
        freqs = (freqs * self.axis_onehot[:, None, None, :]).sum(dim=0)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos() * self.scaling, emb.sin() * self.scaling


def export_chunk_gated_delta_rule(
    query,
    key,
    value,
    g,
    beta,
    chunk_size=64,
    initial_state=None,
    output_final_state=False,
    use_qk_l2norm_in_kernel=False,
):
    """``torch_chunk_gated_delta_rule`` restructured for export (same math).

    * batch and heads are merged so no tensor exceeds rank 4: the Arc GPU plugin (OV 2026.4)
      miscomputes a rank-5 batched MatMul with a fused eltwise post-op;
    * the 63-step in-place forward substitution for T = (I - A)^-1 (A strictly lower) becomes
      recursive block inversion, ``T += M_b * (T A T)`` (T21 = T22 A21 T11), ~5x fewer graph ops;
    * decay exponents G_i - G_j are summed directly, sum_{j<k<=i} g_k, via a constant 0/1 matmul:
      in-chunk |G| reaches ~250, where FP16 subtraction of two cumsums loses the small difference;
    * all state-independent per-chunk terms are batched over chunks; only the inter-chunk
      recurrence stays in the (unrolled) loop, and its outputs are stacked, not slice-assigned.
    """
    l2norm = modeling_qwen3_5.l2norm
    initial_dtype = query.dtype
    if use_qk_l2norm_in_kernel:
        query = l2norm(query, dim=-1, eps=1e-6)
        key = l2norm(key, dim=-1, eps=1e-6)
    query, key, value, beta, g = [x.transpose(1, 2).contiguous().to(torch.float32) for x in (query, key, value, beta, g)]

    batch_size, num_heads, sequence_length, k_head_dim = key.shape
    v_head_dim = value.shape[-1]
    pad_size = (chunk_size - sequence_length % chunk_size) % chunk_size
    query = F.pad(query, (0, 0, 0, pad_size))
    key = F.pad(key, (0, 0, 0, pad_size))
    value = F.pad(value, (0, 0, 0, pad_size))
    beta = F.pad(beta, (0, pad_size))
    g = F.pad(g, (0, pad_size))
    num_chunks = (sequence_length + pad_size) // chunk_size
    query = query * (1 / (query.shape[-1] ** 0.5))

    v_beta = value * beta.unsqueeze(-1)
    k_beta = key * beta.unsqueeze(-1)
    bh = batch_size * num_heads
    query, key, value, k_beta, v_beta = [x.reshape(bh, num_chunks, chunk_size, x.shape[-1]) for x in (query, key, value, k_beta, v_beta)]
    g_steps = g.reshape(bh, num_chunks, chunk_size)
    g = g_steps.cumsum(dim=-1)
    idx = torch.arange(chunk_size)
    pair_sum = (idx[:, None, None] > idx[None, None, :]) & (idx[:, None, None] <= idx[None, :, None])
    pair_sum = pair_sum.to(torch.float32).reshape(chunk_size, chunk_size * chunk_size)
    pair_decay = (g_steps @ pair_sum).reshape(bh, num_chunks, chunk_size, chunk_size)  # [i, j] = G_i - G_j, j <= i
    upper_incl_diag = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool), diagonal=0)
    decay_mask = pair_decay.exp().tril()
    lower = -((k_beta @ key.transpose(-1, -2)) * decay_mask).masked_fill(upper_incl_diag, 0)
    rows = torch.arange(chunk_size)[:, None]
    cols = torch.arange(chunk_size)[None, :]
    attn = torch.eye(chunk_size, dtype=lower.dtype).expand_as(lower)
    block = 1
    while block < chunk_size:
        level_mask = ((rows // (2 * block)) == (cols // (2 * block))) & (rows % (2 * block) >= block) & (cols % (2 * block) < block)
        attn = attn + (attn @ lower @ attn) * level_mask.to(lower.dtype)
        block *= 2

    value = attn @ v_beta
    k_cumdecay = attn @ (k_beta * g.exp().unsqueeze(-1))
    upper = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool), diagonal=1)
    intra = (query @ key.transpose(-1, -2) * decay_mask).masked_fill(upper, 0)
    query_decay = query * g.exp()[..., None]
    key_tail = (key * pair_decay[:, :, -1].exp()[..., None]).transpose(-1, -2)
    chunk_decay = g[:, :, -1].exp()[..., None, None]

    state = torch.zeros(bh, k_head_dim, v_head_dim, dtype=value.dtype) if initial_state is None else initial_state.to(value).reshape(bh, k_head_dim, v_head_dim)
    # Split + squeeze instead of x[:, i]: per-chunk selects export as one Gather kernel each.
    per_chunk = [[t.squeeze(1) for t in x.split(1, dim=1)] for x in (value, k_cumdecay, query_decay, intra, key_tail, chunk_decay)]
    outputs = []
    for value_i, k_cumdecay_i, query_decay_i, intra_i, key_tail_i, chunk_decay_i in zip(*per_chunk):
        v_new = value_i - k_cumdecay_i @ state
        outputs.append(query_decay_i @ state + intra_i @ v_new)
        state = state * chunk_decay_i + key_tail_i @ v_new

    core = torch.stack(outputs, dim=1).reshape(batch_size, num_heads, -1, v_head_dim)[:, :, :sequence_length]
    core = core.transpose(1, 2).contiguous().to(initial_dtype)
    final_state = state.reshape(batch_size, num_heads, k_head_dim, v_head_dim) if output_final_state else None
    return core, final_state


class GatedDeltaRule(nn.Module):
    """Gated delta rule with q/k L2 norm: q, k [B, L, H, K], v [B, L, H, V], g/beta [B, L, H], state [B, H, K, V].

    Returns ``cat(core[B, H, L, V].flatten(), final_state.flatten())``: a single output, because the
    PyTorch frontend cannot unpack tuples from a custom op (``unpack_delta_rule`` splits it). Runs the
    chunked rule in PyTorch; ``internvla_a.ir.gdn_extensions`` converts each call to the recurrent Loop
    that OpenVINO fuses into its native ``GatedDeltaNet`` op.
    """

    def forward(self, query, key, value, g, beta, initial_state):
        core, state = export_chunk_gated_delta_rule(
            query, key, value, g=g, beta=beta, initial_state=initial_state, output_final_state=True, use_qk_l2norm_in_kernel=True
        )
        return torch.cat([core.transpose(1, 2).reshape(-1), state.reshape(-1)])


def unpack_delta_rule(packed, value, state_shape):
    batch, length, heads, v_dim = value.shape
    numel = batch * heads * length * v_dim
    core = packed[:numel].reshape(batch, heads, length, v_dim).transpose(1, 2)
    return core, packed[numel:].reshape(state_shape)


def gated_deltanet_forward(module, hidden, conv_tail=None, initial_state=None, return_state=False, delta_rule=None):
    """``Qwen3_5GatedDeltaNet.forward`` (batch 1, no cache object) in [B, L, C] layout.

    The causal depthwise conv is K shifted multiply-adds over rows of [conv_tail, x]; the Arc GPU
    plugin fails to compile the in-graph GroupConvolution, and [B, C, L] slicing ran on reference
    strided-slice kernels. ``conv_tail`` [B, K-1, C] and ``initial_state`` continue a previous block.
    """
    batch, length, _ = hidden.shape
    kernel = module.conv_kernel_size
    mixed = module.in_proj_qkv(hidden)
    z = module.in_proj_z(hidden).reshape(batch, length, -1, module.head_v_dim)
    b = module.in_proj_b(hidden)
    a = module.in_proj_a(hidden)

    history = conv_tail if conv_tail is not None else mixed.new_zeros(batch, kernel - 1, mixed.shape[-1])
    padded = torch.cat([history, mixed], dim=1)
    weight = module.conv1d.weight[:, 0, :]
    # Conv windows taken with split, not slicing: the Arc plugin runs these slices on a reference kernel.
    windows = []
    for k in range(kernel):
        sizes = (k, length, kernel - 1 - k)
        windows.append(torch.split(padded, [s for s in sizes if s], dim=1)[1 if k else 0])
    conv = windows[0] * weight[:, 0]
    for k in range(1, kernel):
        conv = conv + windows[k] * weight[:, k]
    conv = F.silu(conv)

    query, key, value = torch.split(conv, [module.key_dim, module.key_dim, module.value_dim], dim=-1)
    query = query.reshape(batch, length, -1, module.head_k_dim)
    key = key.reshape(batch, length, -1, module.head_k_dim)
    value = value.reshape(batch, length, -1, module.head_v_dim)
    beta = b.sigmoid()
    g = -module.A_log.float().exp() * F.softplus(a.float() + module.dt_bias)
    if module.num_v_heads // module.num_k_heads > 1:
        query = query.repeat_interleave(module.num_v_heads // module.num_k_heads, dim=2)
        key = key.repeat_interleave(module.num_v_heads // module.num_k_heads, dim=2)

    if delta_rule is None:
        core, state = export_chunk_gated_delta_rule(
            query,
            key,
            value,
            g=g,
            beta=beta,
            initial_state=initial_state,
            output_final_state=return_state,
            use_qk_l2norm_in_kernel=True,
        )
    else:
        state_shape = (batch, value.shape[2], module.head_k_dim, module.head_v_dim)
        state0 = initial_state if initial_state is not None else value.new_zeros(state_shape)
        core, state = unpack_delta_rule(delta_rule(query, key, value, g, beta, state0), value, state_shape)
    core = module.norm(core.reshape(-1, module.head_v_dim), z.reshape(-1, module.head_v_dim))
    out = module.out_proj(core.reshape(batch, length, -1))
    if return_state:
        return out, torch.split(padded, [length, kernel - 1], dim=1)[1], state
    return out


class _CaptureKV:
    """Minimal cache stand-in: ``Qwen3_5Attention`` hands us post-RoPE K/V through ``update``."""

    def __init__(self):
        self.kv: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        self.kv[layer_idx] = (key_states, value_states)
        return key_states, value_states


class _PrefixKV:
    """``Qwen3_5Attention(use_cache=True)`` cache that prepends fixed K/V and records the result."""

    def __init__(self, kv: dict[int, tuple[torch.Tensor, torch.Tensor]]):
        self.prefix = kv
        self.kv: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        prefix_key, prefix_value = self.prefix[layer_idx]
        joint = (torch.cat([prefix_key, key_states], dim=2), torch.cat([prefix_value, value_states], dim=2))
        self.kv[layer_idx] = joint
        return joint


def full_attention_layers(layer_types: list[str]) -> list[int]:
    return [i for i, t in enumerate(layer_types) if t == "full_attention"]


def linear_attention_layers(layer_types: list[str]) -> list[int]:
    return [i for i, t in enumerate(layer_types) if t == "linear_attention"]


def run_decoder_layer(layer, hidden, cos_sin, bias, cache, conv_tail=None, state=None, return_state=False, mixer_only=False, delta_rule=None):
    """Qwen3_5DecoderLayer.forward with explicit masks and explicit linear-attention state."""
    residual = hidden
    hidden = layer.input_layernorm(hidden)
    carried = None
    if layer.layer_type == "linear_attention":
        hidden = gated_deltanet_forward(layer.linear_attn, hidden, conv_tail, state, return_state, delta_rule)
        if return_state:
            hidden, *carried = hidden
    else:
        hidden, _ = layer.self_attn(
            hidden_states=hidden,
            position_embeddings=cos_sin,
            attention_mask=bias,
            past_key_values=cache,
            use_cache=True,
        )
    if mixer_only:
        return None, carried
    hidden = residual + hidden
    return hidden + layer.mlp(layer.post_attention_layernorm(hidden)), carried


class PrefixEncoder(nn.Module):
    def __init__(self, policy, prefix_len: int):
        super().__init__()
        vlm = policy.model.qwen3_5_with_expert.qwen3_5
        self.embed = vlm.get_input_embeddings()
        self.language_model = vlm.language_model
        self.rope = InterleavedMRoPE(self.language_model.rotary_emb)
        self.image_token_id = int(vlm.config.image_token_id)
        self.full_layers = full_attention_layers(list(vlm.config.text_config.layer_types))
        self.delta_rule = GatedDeltaRule()
        self.register_buffer("causal", torch.tril(torch.ones(prefix_len, prefix_len, dtype=torch.bool)), persistent=False)

    def forward(self, input_ids, image_embeds, attention_mask, position_ids):
        embeds = self.embed(input_ids)
        is_image = input_ids == self.image_token_id
        image_index = (torch.cumsum(is_image.to(torch.int64), dim=-1) - 1).clamp(min=0)
        embeds = torch.where(is_image[..., None], image_embeds[image_index], embeds)

        valid = attention_mask.to(torch.bool)
        allowed = self.causal[None, None] & valid[:, None, None, :] & valid[:, None, :, None]
        bias = torch.where(allowed, 0.0, float(ATTENTION_MASK_VALUE))
        cos_sin = self.rope(position_ids)

        cache = _CaptureKV()
        hidden = embeds
        last = self.full_layers[-1]
        for idx, layer in enumerate(self.language_model.layers[: last + 1]):
            hidden, _ = run_decoder_layer(layer, hidden, cos_sin, bias, cache, mixer_only=idx == last, delta_rule=self.delta_rule)
        return tuple(t for i in self.full_layers for t in cache.kv[i])


class LearnableEncoder(nn.Module):
    """Learnable foresight tokens through the action expert, once per chunk.

    Their outputs do not depend on x_t or t (block-causal mask, causal linear attention, learnable
    block first; Phase 0 measured an exact 0.0 difference), so every Euler step can reuse their
    full-attention K/V and each linear layer's conv tail and recurrent state after the block.
    """

    def __init__(self, policy):
        super().__init__()
        model = policy.model
        self.model = model
        self.expert = model.qwen3_5_with_expert.action_expert
        self.rope = InterleavedMRoPE(self.expert.rotary_emb)
        layer_types = list(self.expert.config.layer_types)
        self.full_layers = full_attention_layers(layer_types)
        self.linear_layers = linear_attention_layers(layer_types)
        # Linear-attention layers before the first full-attention layer only see the learnable
        # tokens, so their outputs are constants. Computing them here in FP32 and embedding them
        # avoids an Arc GPU miscompile of this input-independent subgraph (wrong even at f32).
        self.num_constant = self.full_layers[0]
        with torch.no_grad():
            hidden = model.learnable_tokens_in_proj(model.learnable_tokens)[None]
            for idx in range(self.num_constant):
                hidden, (tail, state) = run_decoder_layer(self.expert.layers[idx], hidden, None, None, None, return_state=True)
                self.register_buffer(f"const_tail_{idx}", tail.detach().clone(), persistent=False)
                self.register_buffer(f"const_state_{idx}", state.detach().clone(), persistent=False)
        self.register_buffer("const_hidden", hidden.detach().clone(), persistent=False)
        self.delta_rule = GatedDeltaRule()

    def forward(self, *args):
        kv_flat, learnable_attn_bias, learnable_position_ids = args[:-2], args[-2], args[-1]
        prefix = {layer: (kv_flat[2 * i], kv_flat[2 * i + 1]) for i, layer in enumerate(self.full_layers)}
        hidden = self.const_hidden
        cos_sin = self.rope(learnable_position_ids)
        cache = _PrefixKV(prefix)
        carried = {idx: (getattr(self, f"const_tail_{idx}"), getattr(self, f"const_state_{idx}")) for idx in range(self.num_constant)}
        last = len(self.expert.layers) - 1
        for idx in range(self.num_constant, last + 1):
            hidden, state = run_decoder_layer(
                self.expert.layers[idx], hidden, cos_sin, learnable_attn_bias, cache, return_state=True, mixer_only=idx == last, delta_rule=self.delta_rule
            )
            if state is not None:
                carried[idx] = state
        joint = tuple(t for i in self.full_layers for t in cache.kv[i])
        tails = tuple(carried[i][0] for i in self.linear_layers)
        states = tuple(carried[i][1] for i in self.linear_layers)
        return joint + tails + states


class ActionDenoiser(nn.Module):
    """One flow-matching velocity for the 50 action tokens, continuing from the learnable cache."""

    def __init__(self, policy):
        super().__init__()
        model = policy.model
        self.model = model
        self.expert = model.qwen3_5_with_expert.action_expert
        self.rope = InterleavedMRoPE(self.expert.rotary_emb)
        layer_types = list(self.expert.config.layer_types)
        self.full_layers = full_attention_layers(layer_types)
        self.linear_layers = linear_attention_layers(layer_types)
        self.delta_rule = GatedDeltaRule()

    def unpack(self, args):
        n_full, n_linear = len(self.full_layers), len(self.linear_layers)
        kv_flat = args[: 2 * n_full]
        tails = args[2 * n_full : 2 * n_full + n_linear]
        states = args[2 * n_full + n_linear : 2 * n_full + 2 * n_linear]
        joint = {layer: (kv_flat[2 * i], kv_flat[2 * i + 1]) for i, layer in enumerate(self.full_layers)}
        carried = {layer: (tails[i], states[i]) for i, layer in enumerate(self.linear_layers)}
        return joint, carried, args[-2], args[-1]

    def velocity(self, x_t, time_emb, joint, carried, action_attn_bias, cos_sin):
        model = self.model
        action_emb = model.action_in_proj(x_t)
        hidden = torch.cat([action_emb, time_emb[:, None, :].expand_as(action_emb)], dim=2)
        hidden = model.action_time_mlp_out(F.silu(model.action_time_mlp_in(hidden)))
        cache = _PrefixKV(joint)
        for idx, layer in enumerate(self.expert.layers):
            tail, state = carried.get(idx, (None, None))
            hidden, _ = run_decoder_layer(layer, hidden, cos_sin, action_attn_bias, cache, tail, state, delta_rule=self.delta_rule)
        return model.action_out_proj(self.expert.norm(hidden).float())

    def forward(self, x_t, time_emb, *args):
        joint, carried, bias, position_ids = self.unpack(args)
        return self.velocity(x_t, time_emb, joint, carried, bias, self.rope(position_ids))


class ActionSampler(ActionDenoiser):
    """All Euler steps in one IR: ``x += dt * v(x, t_s)`` with dt = -1/num_steps."""

    def __init__(self, policy):
        super().__init__(policy)
        self.num_steps = int(policy.config.num_inference_steps)

    def forward(self, noise, time_embs, *args):
        joint, carried, bias, position_ids = self.unpack(args)
        cos_sin = self.rope(position_ids)
        dt = torch.tensor(-1.0 / self.num_steps, dtype=torch.float32)
        x_t = noise
        for step in range(self.num_steps):
            x_t = x_t + dt * self.velocity(x_t, time_embs[step : step + 1], joint, carried, bias, cos_sin)
        return x_t


class ActionHead(nn.Module):
    """``LearnableEncoder`` then ``ActionSampler`` in one IR, so the learnable cache stays on the device."""

    def __init__(self, policy):
        super().__init__()
        self.learnable = LearnableEncoder(policy)
        self.sampler = ActionSampler(policy)

    def forward(self, noise, time_embs, *args):
        kv_flat = args[:-4]
        learnable_attn_bias, learnable_position_ids, action_attn_bias, action_position_ids = args[-4:]
        cache = self.learnable(*kv_flat, learnable_attn_bias, learnable_position_ids)
        return self.sampler(noise, time_embs, *cache, action_attn_bias, action_position_ids)


class BatchedVisionEncoder(nn.Module):
    """``Qwen3_5VisionModel`` with cameras on a batch axis: pixel_values [N, P, C] -> image_embeds [N*P/4, D].

    The reference splits attention per image (``cu_seqlens``); with equal grids that is one batched SDPA.
    Position and rotary embeddings depend only on the per-camera grid, so they are precomputed with the
    reference functions. N stays a free axis so one IR can be reshaped to each camera count.
    """

    def __init__(self, policy, grid_thw: list[int]):
        super().__init__()
        self.visual = policy.model.qwen3_5_with_expert.qwen3_5.visual
        grid = torch.tensor([grid_thw], dtype=torch.long)
        with torch.no_grad():
            pos = self.visual.fast_pos_embed_interpolate(grid)
            rotary = self.visual.rot_pos_emb(grid)
        emb = torch.cat((rotary, rotary), dim=-1)
        self.register_buffer("pos_embeds", pos.detach().clone(), persistent=False)
        self.register_buffer("cos", emb.cos()[:, None, :].float(), persistent=False)
        self.register_buffer("sin", emb.sin()[:, None, :].float(), persistent=False)
        self.patches = int(pos.shape[0])

    def attention(self, attn, x):
        q, k, v = attn.qkv(x).reshape(-1, self.patches, 3, attn.num_heads, attn.head_dim).unbind(2)
        dtype = q.dtype
        q, k = q.float(), k.float()
        q = (q * self.cos + modeling_qwen3_5.rotate_half(q) * self.sin).to(dtype)
        k = (k * self.cos + modeling_qwen3_5.rotate_half(k) * self.sin).to(dtype)
        out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), scale=attn.scaling)
        return attn.proj(out.transpose(1, 2).reshape(-1, self.patches, attn.dim))

    def forward(self, pixel_values):
        visual = self.visual
        # Conv3d with kernel == stride over the whole patch is a matmul; the conv needed a 4 ms layout reorder on Arc.
        proj = visual.patch_embed.proj
        hidden = F.linear(pixel_values, proj.weight.reshape(proj.weight.shape[0], -1), proj.bias) + self.pos_embeds
        for blk in visual.blocks:
            hidden = hidden + self.attention(blk.attn, blk.norm1(hidden))
            hidden = hidden + blk.mlp(blk.norm2(hidden))
        return visual.merger(hidden.reshape(-1, hidden.shape[-1]))


class Reference:
    """PyTorch FP32 boundary tensors, produced with the reference modules and call sequence."""

    def __init__(self, policy):
        self.policy = policy
        self.model = policy.model
        self.expert_model = self.model.qwen3_5_with_expert
        self.layer_types = list(self.expert_model.qwen3_5.config.text_config.layer_types)

    @torch.no_grad()
    def image_embeds(self, case) -> np.ndarray:
        pixel_values = torch.from_numpy(case["pixel_values"])
        visual = self.expert_model.qwen3_5.visual
        out = visual(pixel_values.view(-1, pixel_values.shape[-1]), torch.from_numpy(case["image_grid_thw"]).view(-1, 3))
        return out.pooler_output.numpy()

    @torch.no_grad()
    def prefix(self, case):
        ids = torch.from_numpy(case["input_ids"])
        embs, pad, att = self.model.embed_prefix(
            torch.from_numpy(case["pixel_values"]),
            torch.from_numpy(case["image_grid_thw"]),
            ids,
            torch.from_numpy(case["attention_mask"]),
        )
        att_4d = self.model._prepare_attention_masks_4d(make_att_2d_masks(pad, att))
        position_ids = torch.from_numpy(case["position_ids"])
        self.expert_model.qwen3_5.language_model.config._attn_implementation = "eager"
        _, cache = self.expert_model.forward(
            attention_mask=att_4d,
            position_ids=position_ids,
            past_key_values=None,
            inputs_embeds=[embs, None],
            use_cache=True,
            knowledge_insulation=False,
        )
        kv = {i: (cache.key_cache[i].numpy().copy(), cache.value_cache[i].numpy().copy()) for i in full_attention_layers(self.layer_types)}
        return kv
