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

"""The "bridge": a frozen Qwen3-VL backbone that turns images + an instruction into
conditioning tokens for the action head.

Verified against ``Qwen/Qwen3-VL-2B-Instruct`` (text hidden_size = 2048):
``hidden_states[-1]`` over the (image + text) token sequence is returned as ``cond``
``(B, L, 2048)`` and the processor's ``attention_mask`` as ``cond_mask`` ``(B, L)``.

This bridge stays identical across action heads (flow / ACT) — it is the shared,
fixed half of the VLA; only the head is swapped.
"""

import contextlib

import torch
import torchvision.transforms.functional as TF
from torch import Tensor, nn


class Qwen3VLBridge(nn.Module):
    def __init__(self, config):
        super().__init__()
        # Lazy heavy import (transformers is an optional extra in lerobot).
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        self.config = config
        self.feature_layer = config.vlm_feature_layer
        self.freeze = config.freeze_vlm

        self.processor = AutoProcessor.from_pretrained(config.vlm_model_name)
        if config.load_vlm_weights:
            self.vlm = Qwen3VLForConditionalGeneration.from_pretrained(
                config.vlm_model_name, dtype=torch.bfloat16
            )
        else:
            from transformers import AutoConfig

            vlm_cfg = AutoConfig.from_pretrained(config.vlm_model_name)
            self.vlm = Qwen3VLForConditionalGeneration._from_config(vlm_cfg, dtype=torch.bfloat16)

        self._cond_dim = self.vlm.config.text_config.hidden_size
        self._use_lora = bool(getattr(config, "use_lora", False))

        if self._use_lora:
            # Freeze the base Qwen3-VL, then add trainable LoRA adapters to the targeted
            # modules (q_proj/v_proj of the LLM decoder). Only the adapters train.
            from peft import LoraConfig, get_peft_model

            self.vlm.eval()
            for p in self.vlm.parameters():
                p.requires_grad = False
            lora_cfg = LoraConfig(
                r=config.lora_r,
                lora_alpha=config.lora_alpha,
                lora_dropout=config.lora_dropout,
                bias="none",
                target_modules=list(config.lora_target_modules),
            )
            self.vlm = get_peft_model(self.vlm, lora_cfg)
            if getattr(config, "lora_grad_checkpointing", False):
                self.vlm.enable_input_require_grads()  # needed for grad-ckpt through frozen base
                self.vlm.gradient_checkpointing_enable()
            n_lora = sum(p.numel() for p in self.vlm.parameters() if p.requires_grad)
            n_hit = len(getattr(self.vlm, "targeted_module_names", []) or [])
            print(
                f"[bridge] LoRA enabled: r={config.lora_r} targets={config.lora_target_modules} "
                f"hit_modules={n_hit} trainable_lora={n_lora / 1e6:.2f}M",
                flush=True,
            )
        elif self.freeze:
            self.vlm.eval()
            for p in self.vlm.parameters():
                p.requires_grad = False

    @property
    def cond_dim(self) -> int:
        return self._cond_dim

    def train(self, mode: bool = True):
        """Keep a frozen backbone in eval mode even when the policy is set to train."""
        super().train(mode)
        if self.freeze and not self._use_lora:
            self.vlm.eval()  # a fully-frozen backbone stays in eval; LoRA follows train/eval
        return self

    def _build_inputs(self, images: list[Tensor], tasks: list[str]):
        """Assemble the Qwen3-VL multimodal batch from per-camera image tensors + texts.

        images: list (per camera) of (B, C, H, W) float tensors in [0, 1].
        tasks:  list[str] of length B (the language instruction per sample).
        """
        bsize = images[0].shape[0]
        pil_per_sample: list[list] = [[] for _ in range(bsize)]
        for cam in images:
            cam = cam.detach().float().clamp(0.0, 1.0).cpu()
            for b in range(bsize):
                pil_per_sample[b].append(TF.to_pil_image(cam[b]))

        texts, flat_images = [], []
        for b in range(bsize):
            content = [{"type": "image"} for _ in pil_per_sample[b]]
            content.append({"type": "text", "text": tasks[b]})
            messages = [{"role": "user", "content": content}]
            texts.append(
                self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
            )
            flat_images.extend(pil_per_sample[b])

        return self.processor(text=texts, images=flat_images, padding=True, return_tensors="pt")

    def forward(
        self, images: list[Tensor], img_masks, tasks: list[str]
    ) -> tuple[Tensor, Tensor]:
        """Return (cond (B, L, cond_dim) float32, cond_mask (B, L) bool)."""
        device = next(self.vlm.parameters()).device
        inputs = self._build_inputs(images, tasks).to(device)

        # Run with grad when LoRA is active (so adapters get gradients) or when not frozen.
        run_grad = self._use_lora or (not self.freeze)
        ctx = contextlib.nullcontext() if run_grad else torch.no_grad()
        with ctx:
            out = self.vlm(**inputs, output_hidden_states=True, use_cache=False)

        cond = out.hidden_states[self.feature_layer].to(torch.float32)
        cond_mask = inputs["attention_mask"].bool()
        return cond, cond_mask
