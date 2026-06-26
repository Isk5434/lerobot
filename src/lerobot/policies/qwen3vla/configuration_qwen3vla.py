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

"""Config for Qwen3VLA: a Qwen3-VL-backbone VLA with a swappable action head.

Self-built VLA (project so101_qwen3vl_vla, method A):
- A *frozen* Qwen3-VL acts as the vision-language backbone ("bridge").
- A pluggable *action head* consumes the bridge features + proprio state and
  produces an action chunk. Two interchangeable heads (selected by ``head_type``):
  ``"flow"`` (flow-matching, default, à la SmolVLA/pi0) and ``"act"`` (ACT-style).

Unlike SmolVLA, the head does NOT interleave attention with the VLM layers. It
cross-attends to the VLM's final features, which keeps the backbone swap clean
and isolates the research question "does a Qwen3-VL backbone help on SO-101?".
"""

from dataclasses import dataclass, field

from lerobot.configs import NormalizationMode, PreTrainedConfig
from lerobot.optim import AdamWConfig, CosineDecayWithWarmupSchedulerConfig


@PreTrainedConfig.register_subclass("qwen3vla")
@dataclass
class Qwen3VLAConfig(PreTrainedConfig):
    # --- Input / output structure ---
    n_obs_steps: int = 1
    chunk_size: int = 50
    n_action_steps: int = 50

    normalization_mapping: dict[str, NormalizationMode] = field(
        default_factory=lambda: {
            "VISUAL": NormalizationMode.IDENTITY,
            "STATE": NormalizationMode.MEAN_STD,
            "ACTION": NormalizationMode.MEAN_STD,
        }
    )

    # Shorter state / action vectors are padded up to these dims (SO-101 ~6-7 dims).
    max_state_dim: int = 32
    max_action_dim: int = 32

    # Image preprocessing (resize + pad to keep aspect ratio).
    resize_imgs_with_padding: tuple[int, int] = (512, 512)
    empty_cameras: int = 0

    # Language tokenizer (Qwen3-VL processor).
    tokenizer_max_length: int = 48

    # --- Backbone (the "bridge"): frozen Qwen3-VL ---
    vlm_model_name: str = "Qwen/Qwen3-VL-2B-Instruct"  # swap to -4B / -8B for the size sweep
    freeze_vlm: bool = True
    load_vlm_weights: bool = True  # load pretrained Qwen3-VL weights (vs random init)
    # Which VLM hidden states to expose as conditioning. -1 = last layer.
    vlm_feature_layer: int = -1

    # --- LoRA on the backbone (PEFT) ---
    # When use_lora=True the base Qwen3-VL stays frozen and small low-rank adapters are
    # added to the targeted attention projections (q_proj/v_proj of the LLM decoder),
    # trained by the SAME action loss as the head. Recommended workflow: warm-start with a
    # frozen run (use_lora=False), then resume from that checkpoint with use_lora=True.
    use_lora: bool = False
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.0
    lora_target_modules: list[str] = field(default_factory=lambda: ["q_proj", "v_proj"])
    lora_grad_checkpointing: bool = True  # backprop through the backbone -> save VRAM

    # --- Action head (the swappable "hand brain") ---
    head_type: str = "flow"  # "flow" (default) | "act"
    head_hidden_size: int = 1024
    head_num_layers: int = 6
    head_num_heads: int = 8
    head_dim_feedforward: int = 4096
    head_dropout: float = 0.0
    train_state_proj: bool = True

    # --- Flow-matching head specifics ---
    num_steps: int = 10  # Euler integration steps at inference
    min_period: float = 4e-3  # sin-cos timestep encoding sensitivity range
    max_period: float = 4.0

    # --- ACT head specifics (used when head_type == "act") ---
    act_use_vae: bool = True
    act_latent_dim: int = 32
    act_kl_weight: float = 10.0

    # --- Training presets ---
    optimizer_lr: float = 1e-4
    optimizer_betas: tuple[float, float] = (0.9, 0.95)
    optimizer_eps: float = 1e-8
    optimizer_weight_decay: float = 1e-10
    optimizer_grad_clip_norm: float = 10.0

    scheduler_warmup_steps: int = 1_000
    scheduler_decay_steps: int = 30_000
    scheduler_decay_lr: float = 2.5e-6

    def __post_init__(self):
        super().__post_init__()
        if self.n_action_steps > self.chunk_size:
            raise ValueError(
                f"`n_action_steps` ({self.n_action_steps}) cannot exceed `chunk_size` ({self.chunk_size})."
            )
        if self.head_type not in ("flow", "act"):
            raise ValueError(f"`head_type` must be 'flow' or 'act', got {self.head_type!r}.")

    def validate_features(self) -> None:
        if not self.image_features and not self.env_state_feature:
            raise ValueError("You must provide at least one image or the environment state among the inputs.")

    def get_optimizer_preset(self) -> AdamWConfig:
        return AdamWConfig(
            lr=self.optimizer_lr,
            betas=self.optimizer_betas,
            eps=self.optimizer_eps,
            weight_decay=self.optimizer_weight_decay,
            grad_clip_norm=self.optimizer_grad_clip_norm,
        )

    def get_scheduler_preset(self) -> CosineDecayWithWarmupSchedulerConfig:
        return CosineDecayWithWarmupSchedulerConfig(
            peak_lr=self.optimizer_lr,
            decay_lr=self.scheduler_decay_lr,
            num_warmup_steps=self.scheduler_warmup_steps,
            num_decay_steps=self.scheduler_decay_steps,
        )

    @property
    def observation_delta_indices(self) -> list:
        return [0]

    @property
    def action_delta_indices(self) -> list:
        return list(range(self.chunk_size))

    @property
    def reward_delta_indices(self) -> None:
        return None
