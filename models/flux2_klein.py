"""One-step FLUX.2 klein student, using Diffusers components with autograd.

The inference pipeline is used only for the frozen multistep teacher.
Pretrained CUDA execution must still be validated on the target machine.
"""
import torch
from torch import nn


class Flux2KleinStudent(nn.Module):
    def __init__(self, config, device, pipe=None):
        super().__init__()
        from peft import LoraConfig

        if config["num_steps"] != 1:
            raise ValueError("this pilot implements a one-step student")
        dtype = {"bf16": torch.bfloat16, "fp32": torch.float32}[config["weights_dtype"]]
        if pipe is None:
            from diffusers import Flux2KleinPipeline
            pipe = Flux2KleinPipeline.from_pretrained(config["model_id"], torch_dtype=dtype)
        self.pipe = pipe.to(device)
        self.pipe.set_progress_bar_config(disable=True)
        self.config = config
        self.transformer = pipe.transformer.requires_grad_(False)
        self.vae = pipe.vae.requires_grad_(False).eval()
        if pipe.text_encoder is not None:
            pipe.text_encoder.requires_grad_(False).eval()
        self.transformer.add_adapter(LoraConfig(
            r=config["lora_rank"], lora_alpha=config["lora_alpha"], lora_dropout=0.,
            target_modules=config["lora_target_modules"],
        ))
        for parameter in self.transformer.parameters():
            if parameter.requires_grad:
                parameter.data = parameter.data.float()
        if config["gradient_checkpointing"]:
            self.transformer.enable_gradient_checkpointing()
        self._sigmas = None

    @property
    def device(self):
        return next(self.transformer.parameters()).device

    def train(self, mode=True):
        super().train(mode)
        self.vae.eval()
        if self.pipe.text_encoder is not None:
            self.pipe.text_encoder.eval()
        return self

    def forward(self, prompts, rng):
        cfg = self.config
        with torch.no_grad():
            embeds, text_ids = self.pipe.encode_prompt(
                prompt=prompts, device=self.device, max_sequence_length=cfg["max_sequence_length"])
            tokens, image_ids = self.pipe.prepare_latents(
                batch_size=len(prompts), num_latents_channels=self.transformer.config.in_channels // 4,
                height=cfg["height"], width=cfg["width"], dtype=torch.float32,
                device=self.device, generator=rng)
        if self._sigmas is None:
            from diffusers.pipelines.flux2.pipeline_flux2_klein import compute_empirical_mu, retrieve_timesteps
            mu = compute_empirical_mu(image_seq_len=tokens.shape[1], num_steps=1)
            use_flow = getattr(self.pipe.scheduler.config, "use_flow_sigmas", False)
            retrieve_timesteps(self.pipe.scheduler, 1, self.device,
                               sigmas=None if use_flow else [1.0], mu=mu)
            self._sigmas = self.pipe.scheduler.sigmas.detach().float().clone()
        sigmas = self._sigmas.to(self.device)
        velocity = self.transformer(
            hidden_states=tokens.to(self.transformer.dtype),
            timestep=sigmas[0].expand(len(prompts)).to(self.transformer.dtype),
            guidance=None, encoder_hidden_states=embeds, txt_ids=text_ids,
            img_ids=image_ids, return_dict=False,
        )[0]
        tokens = tokens + (sigmas[1] - sigmas[0]) * velocity.float()
        gh = cfg["height"] // (self.pipe.vae_scale_factor * 2)
        gw = cfg["width"] // (self.pipe.vae_scale_factor * 2)
        grid = tokens.transpose(1, 2).reshape(len(prompts), -1, gh, gw)
        bn = self.vae.bn
        scale = (bn.running_var + self.vae.config.batch_norm_eps).sqrt().view(1, -1, 1, 1)
        grid = grid * scale.to(grid) + bn.running_mean.view(1, -1, 1, 1).to(grid)
        latents = self.pipe._unpatchify_latents(grid)
        images = self.vae.decode(latents.to(self.vae.dtype), return_dict=False)[0]
        return (images.float() / 2 + 0.5).clamp(0, 1)

    @torch.no_grad()
    def teacher_sample(self, prompts, rng):
        was_training = self.transformer.training
        self.transformer.eval()
        self.transformer.disable_adapters()
        try:
            return self.pipe(
                prompt=prompts, generator=rng, height=self.config["height"], width=self.config["width"],
                num_inference_steps=self.config["teacher_steps"],
                guidance_scale=self.config["teacher_guidance_scale"],
                max_sequence_length=self.config["max_sequence_length"], output_type="pt",
            ).images.float()
        finally:
            self.transformer.enable_adapters()
            self.transformer.train(was_training)
            self._sigmas = None
