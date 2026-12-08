"""Real UNet attention LoRA optimization with frozen text/VAE/ControlNet components.

Imports torch/diffusers/PEFT only when instantiated. Targets and control outlines come from the
same licensed page; the latter uses white-on-black edges, matching the scribble pipeline.
"""

from __future__ import annotations

import hashlib
import io
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageFilter

from primer.illustration.lora_data import LoraDataset, LoraTrainConfig
from primer.illustration.model import DiffusersPipeline, IllustrationConfig


def edge_control(data: bytes, size: int) -> Image.Image:
    """Public-page outlines for reconstruction training and its paired diagnostic only."""
    with Image.open(io.BytesIO(data)) as opened:
        edge = opened.convert("RGB").resize((size, size)).convert("L").filter(ImageFilter.FIND_EDGES)
    pixels = np.asarray(edge).copy()
    pixels[[0, -1], :] = 0
    pixels[:, [0, -1]] = 0
    if not (pixels > 32).any():
        raise ValueError("conditioning image has no control edges")
    return Image.fromarray((pixels > 32).astype(np.uint8) * 255).convert("RGB")


class LoraBackend:
    def __init__(
        self,
        config: IllustrationConfig,
        settings: LoraTrainConfig,
        dataset: LoraDataset,
        weights_dir: Path,
        device: str | None = None,
    ):
        import torch
        from diffusers import DDPMScheduler
        from peft import LoraConfig

        torch.manual_seed(settings.seed)
        torch.set_num_threads(4)
        self.torch = torch
        self.settings = settings
        self.device = device or (
            "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        )
        if self.device == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("the requested MPS device is unavailable")
        wrapped = DiffusersPipeline(config, device=self.device, weights_dir=weights_dir)
        wrapped.load()
        # Components are shared with the area's serving loader; no second checkpoint loader.
        self.pipe = wrapped._pipe
        self.pipe.to(dtype=torch.float32)
        for model in (self.pipe.unet, self.pipe.vae, self.pipe.text_encoder, self.pipe.controlnet):
            model.requires_grad_(False)
            model.eval()
        self.scheduler = DDPMScheduler.from_config(self.pipe.scheduler.config)
        self.encoded: dict[str, list[dict[str, Any]]] = {split: [] for split in ("train", "val", "test")}
        for row in dataset.examples:
            self.encoded[row.split].append(self._encode(row.pinned_image(), row.caption))
        # Cached latents/text are enough for optimization; free GPU space for UNet activations.
        self.pipe.vae.to("cpu")
        self.pipe.text_encoder.to("cpu")
        if self.device == "mps":
            torch.mps.empty_cache()
        elif self.device == "cuda":
            torch.cuda.empty_cache()
        self.pipe.unet.add_adapter(
            LoraConfig(
                r=settings.rank,
                lora_alpha=settings.rank,
                init_lora_weights="gaussian",
                target_modules=["to_k", "to_q", "to_v", "to_out.0"],
            )
        )
        if settings.gradient_checkpointing:
            self.pipe.unet.enable_gradient_checkpointing()
        self.parameters = [p for p in self.pipe.unet.parameters() if p.requires_grad]
        if not self.parameters:
            raise RuntimeError("no trainable LoRA parameters were installed")
        if any(p.requires_grad and "lora_" not in name for name, p in self.pipe.unet.named_parameters()):
            raise RuntimeError("a base UNet parameter would train")
        self.optimizer = torch.optim.AdamW(
            self.parameters, lr=settings.learning_rate, weight_decay=settings.weight_decay
        )
        self.initial_fingerprint = self.adapter_fingerprint()

    def _encode(self, data: bytes, caption: str) -> dict[str, Any]:
        torch = self.torch
        image = Image.open(io.BytesIO(data)).convert("RGB").resize((self.settings.resolution,) * 2)
        pixels = np.asarray(image, dtype=np.float32) / 127.5 - 1
        control = np.asarray(edge_control(data, self.settings.resolution), dtype=np.float32) / 255
        tensor = torch.from_numpy(pixels.transpose(2, 0, 1).copy()).unsqueeze(0).to(self.device)
        tokens = self.pipe.tokenizer(
            caption,
            padding="max_length",
            max_length=self.pipe.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        ).input_ids.to(self.device)
        with torch.no_grad():
            latent = self.pipe.vae.encode(tensor).latent_dist.mean * self.pipe.vae.config.scaling_factor
            text = self.pipe.text_encoder(tokens, return_dict=False)[0]
        return {
            "latent": latent.cpu(),
            "text": text.cpu(),
            "control": torch.from_numpy(control.transpose(2, 0, 1).copy()).unsqueeze(0),
        }

    def _loss(self, batch: dict[str, Any], seed: int):
        torch = self.torch
        generator = torch.Generator("cpu").manual_seed(seed)
        latent = batch["latent"].to(self.device)
        noise = torch.randn(latent.shape, generator=generator).to(self.device)
        timestep = torch.randint(0, self.scheduler.config.num_train_timesteps, (1,), generator=generator).to(
            self.device
        )
        noisy = self.scheduler.add_noise(latent, noise, timestep)
        text = batch["text"].to(self.device)
        with torch.no_grad():
            down, mid = self.pipe.controlnet(
                noisy,
                timestep,
                encoder_hidden_states=text,
                controlnet_cond=batch["control"].to(self.device),
                return_dict=False,
            )
        prediction = self.pipe.unet(
            noisy,
            timestep,
            encoder_hidden_states=text,
            down_block_additional_residuals=down,
            mid_block_additional_residual=mid,
        ).sample
        target = (
            noise
            if self.scheduler.config.prediction_type == "epsilon"
            else self.scheduler.get_velocity(latent, noise, timestep)
        )
        return torch.nn.functional.mse_loss(prediction.float(), target.float())

    def step(self, index: int) -> dict[str, float]:
        torch = self.torch
        self.pipe.unet.train()
        self.optimizer.zero_grad(set_to_none=True)
        loss = self._loss(
            self.encoded["train"][index % len(self.encoded["train"])], self.settings.seed + index
        )
        if not torch.isfinite(loss).item():
            raise FloatingPointError("non-finite training loss; no optimizer step taken")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(self.parameters, self.settings.max_grad_norm)
        if not torch.isfinite(norm).item():
            self.optimizer.zero_grad(set_to_none=True)
            raise FloatingPointError("non-finite gradient; no optimizer step taken")
        self.optimizer.step()
        return {"loss": float(loss.detach().cpu()), "grad_norm": float(norm.detach().cpu())}

    def validation_loss(self, split: str, *, adapter: bool) -> float:
        torch = self.torch
        self.pipe.unet.eval()
        self.pipe.enable_lora() if adapter else self.pipe.disable_lora()
        try:
            with torch.no_grad():
                values = [
                    float(self._loss(row, self.settings.seed + 100000 + i).cpu())
                    for i, row in enumerate(self.encoded[split])
                ]
            return sum(values) / len(values)
        finally:
            self.pipe.enable_lora()

    def adapter_fingerprint(self) -> str:
        from peft import get_peft_model_state_dict

        state = get_peft_model_state_dict(self.pipe.unet)
        digest = hashlib.sha256()
        for key, tensor in sorted(state.items()):
            digest.update(key.encode())
            digest.update(tensor.detach().float().cpu().numpy().tobytes())
        return digest.hexdigest()

    def save(self, folder: Path) -> Path:
        from diffusers import StableDiffusionPipeline
        from diffusers.utils import convert_state_dict_to_diffusers
        from peft import get_peft_model_state_dict
        from safetensors.torch import load_file

        state = convert_state_dict_to_diffusers(get_peft_model_state_dict(self.pipe.unet))
        state = {k: v.detach().float().cpu() for k, v in state.items()}
        StableDiffusionPipeline.save_lora_weights(folder, unet_lora_layers=state, safe_serialization=True)
        path = folder / "pytorch_lora_weights.safetensors"
        saved = load_file(path)
        if any(not self.torch.equal(value, saved["unet." + key]) for key, value in state.items()):
            raise RuntimeError("exported LoRA weights do not read back equal")
        return path
