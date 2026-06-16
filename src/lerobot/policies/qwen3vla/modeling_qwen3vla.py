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

"""Qwen3VLA: a Qwen3-VL-backbone VLA with a swappable action head.

``Qwen3VLAModel`` binds the frozen :class:`Qwen3VLBridge` ("bridge") to a pluggable
:class:`ActionHead` and exposes exactly the contract the policy wrapper calls:
``forward(...) -> per-element losses`` and ``sample_actions(...) -> action chunk``.

``Qwen3VLAPolicy`` reuses the SmolVLA-style outer wrapper (data prep, action queue)
but only swaps ``self.model``. Language is read from the raw ``task`` strings and fed
to the bridge's Qwen3-VL processor (no separate tokenization step).
"""

from collections import deque

import torch
from torch import Tensor, nn

from lerobot.utils.constants import ACTION, OBS_STATE
from lerobot.utils.import_utils import require_package

from ..pretrained import PreTrainedPolicy
from ..utils import populate_queues
from .action_heads import make_action_head
from .bridge_qwen3vl import Qwen3VLBridge
from .configuration_qwen3vla import Qwen3VLAConfig


def pad_vector(vector: Tensor, new_dim: int) -> Tensor:
    """Right-pad the last dim of ``vector`` with zeros up to ``new_dim``."""
    if vector.shape[-1] == new_dim:
        return vector
    shape = list(vector.shape)
    cur = shape[-1]
    shape[-1] = new_dim
    out = torch.zeros(*shape, dtype=vector.dtype, device=vector.device)
    out[..., :cur] = vector
    return out


class Qwen3VLAModel(nn.Module):
    """Bridge (frozen Qwen3-VL) + pluggable action head."""

    def __init__(self, config: Qwen3VLAConfig):
        super().__init__()
        self.config = config
        self.bridge = Qwen3VLBridge(config)
        self.head = make_action_head(config, cond_dim=self.bridge.cond_dim)

    def forward(self, images, img_masks, tasks, state, actions, noise=None, time=None) -> Tensor:
        cond, cond_mask = self.bridge(images, img_masks, tasks)
        return self.head.compute_loss(cond, cond_mask, state.float(), actions.float(), noise, time)

    def sample_actions(self, images, img_masks, tasks, state, noise=None, **kwargs) -> Tensor:
        cond, cond_mask = self.bridge(images, img_masks, tasks)
        return self.head.predict(cond, cond_mask, state.float(), noise=noise, **kwargs)


class Qwen3VLAPolicy(PreTrainedPolicy):
    """Wrapper to train and run Qwen3VLA within LeRobot (mirrors SmolVLAPolicy)."""

    config_class = Qwen3VLAConfig
    name = "qwen3vla"

    def __init__(self, config: Qwen3VLAConfig, **kwargs):
        require_package("transformers", extra="transformers-dep")
        super().__init__(config)
        config.validate_features()
        self.config = config
        self.model = Qwen3VLAModel(config)
        self.reset()

    def reset(self):
        self._queues = {ACTION: deque(maxlen=self.config.n_action_steps)}

    def get_optim_params(self):
        # Frozen backbone params have requires_grad=False; only train head + projections.
        return (p for p in self.parameters() if p.requires_grad)

    # --- data prep ---
    def _get_tasks(self, batch: dict, bsize: int) -> list[str]:
        tasks = batch.get("task")
        if tasks is None:
            tasks = [""] * bsize
        elif isinstance(tasks, str):
            tasks = [tasks] * bsize
        return list(tasks)

    def prepare_images(self, batch: dict):
        """Collect present camera frames as float tensors in [0, 1] (the bridge's
        Qwen3-VL processor handles resizing / normalization itself)."""
        images, img_masks = [], []
        present = [key for key in self.config.image_features if key in batch]
        if not present:
            raise ValueError(
                f"No image features found in batch. Expected one of {list(self.config.image_features)}, "
                f"got {list(batch)}."
            )
        for key in present:
            img = batch[key][:, -1] if batch[key].ndim == 5 else batch[key]
            img = img.float().clamp(0.0, 1.0)
            images.append(img)
            mask = torch.ones(img.shape[0], dtype=torch.bool, device=img.device)
            img_masks.append(mask)
        return images, img_masks

    def prepare_state(self, batch: dict) -> Tensor:
        state = batch[OBS_STATE][:, -1, :] if batch[OBS_STATE].ndim > 2 else batch[OBS_STATE]
        return pad_vector(state, self.config.max_state_dim)

    def prepare_action(self, batch: dict) -> Tensor:
        return pad_vector(batch[ACTION], self.config.max_action_dim)

    # --- inference ---
    def _get_action_chunk(self, batch: dict, noise: Tensor | None = None, **kwargs) -> Tensor:
        images, img_masks = self.prepare_images(batch)
        state = self.prepare_state(batch)
        tasks = self._get_tasks(batch, state.shape[0])
        actions = self.model.sample_actions(images, img_masks, tasks, state, noise=noise, **kwargs)
        original_action_dim = self.config.action_feature.shape[0]
        return actions[:, :, :original_action_dim]

    @torch.no_grad()
    def predict_action_chunk(self, batch: dict, noise: Tensor | None = None, **kwargs) -> Tensor:
        self.eval()
        self._queues = populate_queues(self._queues, batch, exclude_keys=[ACTION])
        return self._get_action_chunk(batch, noise, **kwargs)

    @torch.no_grad()
    def select_action(self, batch: dict, noise: Tensor | None = None, **kwargs) -> Tensor:
        self.eval()
        self._queues = populate_queues(self._queues, batch, exclude_keys=[ACTION])
        if len(self._queues[ACTION]) == 0:
            actions = self._get_action_chunk(batch, noise)
            self._queues[ACTION].extend(actions.transpose(0, 1)[: self.config.n_action_steps])
        return self._queues[ACTION].popleft()

    # --- training ---
    def forward(self, batch: dict, noise=None, time=None) -> tuple[Tensor, dict]:
        images, img_masks = self.prepare_images(batch)
        state = self.prepare_state(batch)
        actions = self.prepare_action(batch)
        tasks = self._get_tasks(batch, state.shape[0])
        actions_is_pad = batch.get("action_is_pad")

        losses = self.model.forward(images, img_masks, tasks, state, actions, noise, time)
        original_action_dim = self.config.action_feature.shape[0]
        losses = losses[:, :, :original_action_dim]
        loss_dict = {"losses_after_forward": losses.clone().mean().item()}

        if actions_is_pad is not None:
            losses = losses * (~actions_is_pad).unsqueeze(-1)
            num_valid = ((~actions_is_pad).sum() * losses.shape[-1]).clamp_min(1)
            loss = losses.sum() / num_valid
        else:
            loss = losses.mean()

        loss_dict["loss"] = loss.item()
        return loss, loss_dict
