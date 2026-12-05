"""Actual Diffusers/PEFT components with random tiny weights, no downloads."""
import pytest
import torch

pytest.importorskip("diffusers")
pytest.importorskip("peft")
pytest.importorskip("transformers")

from diffusers import AutoencoderKLFlux2, FlowMatchEulerDiscreteScheduler, Flux2KleinPipeline, Flux2Transformer2DModel
from models.flux2_klein import Flux2KleinStudent
from utils.tfd_config import load_config


def make_student():
    torch.manual_seed(17)
    torch.set_num_threads(1)
    transformer = Flux2Transformer2DModel(
        in_channels=16, patch_size=1, num_layers=1, num_single_layers=1,
        num_attention_heads=2, attention_head_dim=16, joint_attention_dim=24,
        timestep_guidance_channels=32, axes_dims_rope=(4, 4, 4, 4), guidance_embeds=False,
    )
    vae = AutoencoderKLFlux2(
        block_out_channels=(8, 16), down_block_types=("DownEncoderBlock2D",) * 2,
        up_block_types=("UpDecoderBlock2D",) * 2, layers_per_block=1,
        latent_channels=4, norm_num_groups=4, sample_size=32,
    )
    pipe = Flux2KleinPipeline(transformer=transformer, vae=vae,
                              scheduler=FlowMatchEulerDiscreteScheduler(), text_encoder=None, tokenizer=None)
    embeddings = torch.randn(2, 5, 24)
    encode = pipe.encode_prompt
    def encode_fixed(**kwargs):
        kwargs["prompt"] = None
        if kwargs.get("prompt_embeds") is None:
            kwargs["prompt_embeds"] = embeddings
        return encode(**kwargs)
    pipe.encode_prompt = encode_fixed
    cfg = load_config("configs/e3.yaml")["model"]
    cfg.update(height=32, width=32, weights_dtype="fp32", gradient_checkpointing=False,
               lora_rank=4, lora_alpha=8, teacher_steps=2, teacher_guidance_scale=1.)
    return Flux2KleinStudent(cfg, "cpu", pipe=pipe), embeddings


def test_one_step_matches_actual_diffusers_pipeline():
    model, embeddings = make_student()
    model.eval()
    with torch.no_grad():
        actual = model(["a", "b"], torch.Generator().manual_seed(3))
        expected = model.pipe(prompt_embeds=embeddings, height=32, width=32,
                              num_inference_steps=1, guidance_scale=1.,
                              generator=torch.Generator().manual_seed(3), output_type="pt").images
    assert actual.shape == (2, 3, 32, 32)
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)


def test_actual_peft_backward_and_frozen_teacher():
    model, _ = make_student()
    trainable = {n: p for n, p in model.named_parameters() if p.requires_grad}
    assert trainable and all("lora" in n for n in trainable)
    model.train()
    model(["a", "b"], torch.Generator().manual_seed(5)).square().mean().backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in trainable.values())
    assert all(p.grad is None for p in model.vae.parameters())
    before = model.teacher_sample(["a", "b"], torch.Generator().manual_seed(6))
    with torch.no_grad():
        for name, p in trainable.items():
            if "lora_B" in name:
                p.normal_(std=.3)
    after = model.teacher_sample(["a", "b"], torch.Generator().manual_seed(6))
    torch.testing.assert_close(before, after, atol=0, rtol=0)
    assert model._sigmas is None
