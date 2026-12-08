"""Real attention adapters optimize and reload without network or pretrained downloads."""

from types import SimpleNamespace

import pytest

from primer.illustration.lora_data import LoraTrainConfig


def test_real_lora_step_freezes_base_and_exports_reloadable_weights(tmp_path):
    torch = pytest.importorskip("torch")
    diffusers = pytest.importorskip("diffusers")
    peft = pytest.importorskip("peft")
    from primer.illustration.lora_backend import LoraBackend

    torch.manual_seed(42)
    torch.set_num_threads(1)
    unet = diffusers.UNet2DConditionModel(
        sample_size=8,
        in_channels=4,
        out_channels=4,
        layers_per_block=1,
        block_out_channels=(16, 32),
        down_block_types=("CrossAttnDownBlock2D", "DownBlock2D"),
        up_block_types=("UpBlock2D", "CrossAttnUpBlock2D"),
        cross_attention_dim=8,
        attention_head_dim=4,
        norm_num_groups=4,
    )
    control = diffusers.ControlNetModel.from_unet(unet, conditioning_embedding_out_channels=(4, 8, 8, 16))
    unet.requires_grad_(False)
    control.requires_grad_(False)
    original = {key: value.detach().clone() for key, value in unet.named_parameters()}
    unet.add_adapter(peft.LoraConfig(r=2, lora_alpha=2, target_modules=["to_q", "to_v"]))
    backend = LoraBackend.__new__(LoraBackend)
    backend.torch = torch
    backend.device = "cpu"
    backend.settings = LoraTrainConfig(max_steps=1, wall_clock_minutes=1, rank=2)
    backend.pipe = SimpleNamespace(
        unet=unet, controlnet=control, enable_lora=unet.enable_adapters, disable_lora=unet.disable_adapters
    )
    backend.scheduler = diffusers.DDPMScheduler(num_train_timesteps=10)
    batch = {
        "latent": torch.randn(1, 4, 8, 8),
        "text": torch.randn(1, 4, 8),
        "control": torch.randn(1, 3, 64, 64),
    }
    backend.encoded = {split: [batch] for split in ("train", "val", "test")}
    backend.parameters = [p for p in unet.parameters() if p.requires_grad]
    backend.optimizer = torch.optim.AdamW(backend.parameters, lr=0.001)
    before = backend.adapter_fingerprint()
    baseline = backend.validation_loss("val", adapter=False)
    result = backend.step(0)
    assert result["loss"] > 0 and result["grad_norm"] > 0
    assert backend.adapter_fingerprint() != before
    assert backend.validation_loss("val", adapter=False) == baseline
    # PEFT inserts base_layer into projection names, without changing the frozen tensor.
    for name, value in unet.named_parameters():
        if "lora_" not in name:
            assert not value.requires_grad
            assert torch.equal(value, original[name.replace(".base_layer", "")])
    assert all(not p.requires_grad and p.grad is None for p in control.parameters())
    exported = backend.save(tmp_path)
    assert exported.is_file()
    from safetensors.torch import load_file

    state = load_file(exported)
    assert state and all(key.startswith("unet.") for key in state)
