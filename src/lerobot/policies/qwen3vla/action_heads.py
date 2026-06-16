# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Pluggable action heads for Qwen3VLA.

The frozen Qwen3-VL backbone produces conditioning tokens ``cond`` (the "bridge").
An :class:`ActionHead` consumes those tokens + proprio ``state`` and produces an
action chunk. Heads are interchangeable behind a tiny contract so we can start
with flow-matching and later drop in ACT for a flow-vs-ACT comparison.

Contract (both methods operate on padded action dim ``max_action_dim``):
    compute_loss(cond, cond_mask, state, actions, ...) -> losses (B, chunk, max_action_dim)
    predict(cond, cond_mask, state, ...)               -> actions (B, chunk, max_action_dim)

Shapes:
    cond:       (B, L, cond_dim)  VLM feature tokens
    cond_mask:  (B, L)            bool, True = valid token
    state:      (B, max_state_dim)
    actions:    (B, chunk, max_action_dim)
"""

import abc
import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def create_sinusoidal_pos_embedding(
    time: Tensor, dimension: int, min_period: float, max_period: float
) -> Tensor:
    """Sine-cosine encoding of a 1-D ``time`` tensor (shape ``(B,)``) -> ``(B, dimension)``."""
    if dimension % 2 != 0:
        raise ValueError(f"dimension ({dimension}) must be divisible by 2")
    if time.ndim != 1:
        raise ValueError("The time tensor is expected to be of shape `(batch_size,)`.")
    device = time.device
    fraction = torch.linspace(0.0, 1.0, dimension // 2, dtype=torch.float32, device=device)
    period = min_period * (max_period / min_period) ** fraction
    scaling_factor = 1.0 / period * 2 * math.pi
    sin_input = scaling_factor[None, :] * time[:, None]
    return torch.cat([torch.sin(sin_input), torch.cos(sin_input)], dim=1)


class ActionHead(nn.Module, abc.ABC):
    """Base contract for a swappable action head (see module docstring)."""

    @abc.abstractmethod
    def compute_loss(
        self,
        cond: Tensor,
        cond_mask: Tensor,
        state: Tensor,
        actions: Tensor,
        noise: Tensor | None = None,
        time: Tensor | None = None,
    ) -> Tensor:
        """Return per-element training losses of shape ``(B, chunk_size, max_action_dim)``."""

    @abc.abstractmethod
    def predict(
        self,
        cond: Tensor,
        cond_mask: Tensor,
        state: Tensor,
        noise: Tensor | None = None,
        **kwargs,
    ) -> Tensor:
        """Return a predicted action chunk of shape ``(B, chunk_size, max_action_dim)``."""


class _CrossAttnDecoder(nn.Module):
    """Transformer decoder shared by the heads: self-attention over the action-chunk
    tokens, cross-attention to ``memory`` = [projected cond tokens; state token]."""

    def __init__(
        self,
        cond_dim: int,
        hidden_size: int,
        num_layers: int,
        num_heads: int,
        dim_feedforward: int,
        dropout: float,
        max_state_dim: int,
        chunk_size: int,
        train_state_proj: bool = True,
    ):
        super().__init__()
        self.cond_proj = nn.Linear(cond_dim, hidden_size)
        self.state_proj = nn.Linear(max_state_dim, hidden_size)
        for p in self.state_proj.parameters():
            p.requires_grad = train_state_proj
        self.pos_emb = nn.Parameter(torch.zeros(1, chunk_size, hidden_size))
        nn.init.normal_(self.pos_emb, std=0.02)
        layer = nn.TransformerDecoderLayer(
            d_model=hidden_size,
            nhead=num_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(layer, num_layers=num_layers)

    def build_memory(self, cond: Tensor, cond_mask: Tensor, state: Tensor) -> tuple[Tensor, Tensor]:
        """Return (memory (B, L+1, H), memory_key_padding_mask (B, L+1) with True = ignore)."""
        memory = self.cond_proj(cond)
        state_tok = self.state_proj(state)[:, None, :]  # (B, 1, H)
        memory = torch.cat([memory, state_tok], dim=1)
        # nn.Transformer expects True where keys should be *masked out*.
        state_valid = torch.ones(cond_mask.shape[0], 1, dtype=torch.bool, device=cond_mask.device)
        valid = torch.cat([cond_mask.bool(), state_valid], dim=1)
        return memory, ~valid

    def forward(self, tgt: Tensor, memory: Tensor, memory_key_padding_mask: Tensor) -> Tensor:
        tgt = tgt + self.pos_emb[:, : tgt.shape[1]]
        return self.decoder(tgt, memory, memory_key_padding_mask=memory_key_padding_mask)


class FlowMatchingHead(ActionHead):
    """Flow-matching action head (SmolVLA / pi0 style), conditioned by cross-attention.

    Training target is the constant velocity field ``u_t = noise - actions`` along the
    straight path ``x_t = t * noise + (1 - t) * actions``; the head regresses ``v_t`` to
    it with MSE. Inference integrates ``x_t`` from noise (t=1) to action (t=0) with
    ``num_steps`` Euler steps.
    """

    def __init__(
        self,
        cond_dim: int,
        hidden_size: int = 1024,
        num_layers: int = 6,
        num_heads: int = 8,
        dim_feedforward: int = 4096,
        dropout: float = 0.0,
        max_action_dim: int = 32,
        max_state_dim: int = 32,
        chunk_size: int = 50,
        min_period: float = 4e-3,
        max_period: float = 4.0,
        num_steps: int = 10,
        train_state_proj: bool = True,
    ):
        super().__init__()
        self.max_action_dim = max_action_dim
        self.chunk_size = chunk_size
        self.hidden_size = hidden_size
        self.min_period = min_period
        self.max_period = max_period
        self.num_steps = num_steps

        self.body = _CrossAttnDecoder(
            cond_dim, hidden_size, num_layers, num_heads, dim_feedforward, dropout,
            max_state_dim, chunk_size, train_state_proj,
        )
        self.action_in_proj = nn.Linear(max_action_dim, hidden_size)
        self.action_out_proj = nn.Linear(hidden_size, max_action_dim)
        self.action_time_mlp_in = nn.Linear(hidden_size * 2, hidden_size)
        self.action_time_mlp_out = nn.Linear(hidden_size, hidden_size)

    def sample_noise(self, shape, device) -> Tensor:
        return torch.normal(0.0, 1.0, size=shape, dtype=torch.float32, device=device)

    def sample_time(self, bsize, device) -> Tensor:
        # Beta(1.5, 1.0) biases sampling toward t->0 (closer to clean actions), as in SmolVLA.
        beta = torch.distributions.Beta(1.5, 1.0).sample((bsize,)).to(device=device, dtype=torch.float32)
        return beta * 0.999 + 0.001

    def _embed_action_time(self, noisy_actions: Tensor, timestep: Tensor) -> Tensor:
        """Fuse a noisy action chunk with its timestep -> action-token sequence (B, chunk, H)."""
        action_emb = self.action_in_proj(noisy_actions)
        time_emb = create_sinusoidal_pos_embedding(
            timestep, self.hidden_size, self.min_period, self.max_period
        ).to(dtype=action_emb.dtype)
        time_emb = time_emb[:, None, :].expand_as(action_emb)
        x = torch.cat([action_emb, time_emb], dim=2)
        x = self.action_time_mlp_in(x)
        x = F.silu(x)
        return self.action_time_mlp_out(x)

    def _velocity(self, x_t: Tensor, timestep: Tensor, memory: Tensor, mem_pad: Tensor) -> Tensor:
        tokens = self._embed_action_time(x_t, timestep)
        out = self.body(tokens, memory, mem_pad)
        return self.action_out_proj(out.to(dtype=torch.float32))

    def compute_loss(self, cond, cond_mask, state, actions, noise=None, time=None) -> Tensor:
        if noise is None:
            noise = self.sample_noise(actions.shape, actions.device)
        if time is None:
            time = self.sample_time(actions.shape[0], actions.device)
        t = time[:, None, None]
        x_t = t * noise + (1 - t) * actions
        u_t = noise - actions
        memory, mem_pad = self.body.build_memory(cond, cond_mask, state)
        v_t = self._velocity(x_t, time, memory, mem_pad)
        return F.mse_loss(u_t, v_t, reduction="none")

    @torch.no_grad()
    def predict(self, cond, cond_mask, state, noise=None, **kwargs) -> Tensor:
        bsize = state.shape[0]
        device = state.device
        if noise is None:
            noise = self.sample_noise((bsize, self.chunk_size, self.max_action_dim), device)
        memory, mem_pad = self.body.build_memory(cond, cond_mask, state)
        dt = -1.0 / self.num_steps
        x_t = noise
        for step in range(self.num_steps):
            t = 1.0 + step * dt
            t_tensor = torch.full((bsize,), t, dtype=torch.float32, device=device)
            v_t = self._velocity(x_t, t_tensor, memory, mem_pad)
            x_t = x_t + dt * v_t
        return x_t


class ACTHead(ActionHead):
    """ACT-style action head: learned query tokens cross-attend to [cond; state] and decode
    the whole action chunk in a single forward pass, trained with L1 regression.

    Deterministic v1 (no CVAE latent yet — that is a planned refinement; ``use_vae`` /
    ``latent_dim`` are accepted for forward-compat but unused). Drop-in replacement for
    :class:`FlowMatchingHead`: same ``compute_loss`` / ``predict`` contract, and it reuses
    the same cross-attention decoder + conditioning, so flow-vs-ACT is a clean comparison.
    """

    def __init__(
        self,
        cond_dim: int,
        hidden_size: int = 1024,
        num_layers: int = 6,
        num_heads: int = 8,
        dim_feedforward: int = 4096,
        dropout: float = 0.0,
        max_action_dim: int = 32,
        max_state_dim: int = 32,
        chunk_size: int = 50,
        train_state_proj: bool = True,
        use_vae: bool = False,
        latent_dim: int = 32,
    ):
        super().__init__()
        self.max_action_dim = max_action_dim
        self.chunk_size = chunk_size
        self.hidden_size = hidden_size
        self.body = _CrossAttnDecoder(
            cond_dim, hidden_size, num_layers, num_heads, dim_feedforward, dropout,
            max_state_dim, chunk_size, train_state_proj,
        )
        self.action_out_proj = nn.Linear(hidden_size, max_action_dim)

    def _decode(self, cond: Tensor, cond_mask: Tensor, state: Tensor) -> Tensor:
        memory, mem_pad = self.body.build_memory(cond, cond_mask, state)
        # Learned query tokens come from the decoder's positional embedding (tgt starts at 0).
        tgt = torch.zeros(
            state.shape[0], self.chunk_size, self.hidden_size, device=memory.device, dtype=memory.dtype
        )
        out = self.body(tgt, memory, mem_pad)
        return self.action_out_proj(out)

    def compute_loss(self, cond, cond_mask, state, actions, noise=None, time=None) -> Tensor:
        a_hat = self._decode(cond, cond_mask, state)
        return F.l1_loss(a_hat, actions, reduction="none")

    @torch.no_grad()
    def predict(self, cond, cond_mask, state, noise=None, **kwargs) -> Tensor:
        return self._decode(cond, cond_mask, state)


def make_action_head(config, cond_dim: int) -> ActionHead:
    """Build the action head selected by ``config.head_type`` (the swap point)."""
    if config.head_type == "flow":
        return FlowMatchingHead(
            cond_dim=cond_dim,
            hidden_size=config.head_hidden_size,
            num_layers=config.head_num_layers,
            num_heads=config.head_num_heads,
            dim_feedforward=config.head_dim_feedforward,
            dropout=config.head_dropout,
            max_action_dim=config.max_action_dim,
            max_state_dim=config.max_state_dim,
            chunk_size=config.chunk_size,
            min_period=config.min_period,
            max_period=config.max_period,
            num_steps=config.num_steps,
            train_state_proj=config.train_state_proj,
        )
    if config.head_type == "act":
        return ACTHead(
            cond_dim=cond_dim,
            hidden_size=config.head_hidden_size,
            num_layers=config.head_num_layers,
            num_heads=config.head_num_heads,
            dim_feedforward=config.head_dim_feedforward,
            dropout=config.head_dropout,
            max_action_dim=config.max_action_dim,
            max_state_dim=config.max_state_dim,
            chunk_size=config.chunk_size,
            train_state_proj=config.train_state_proj,
            use_vae=config.act_use_vae,
            latent_dim=config.act_latent_dim,
        )
    raise ValueError(f"Unknown head_type: {config.head_type!r}")
