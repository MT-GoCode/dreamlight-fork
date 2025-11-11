#!/usr/bin/env python3
"""
DreamLight Image Harmonization - Separate Foreground/Background Version

This script takes:
- A foreground image (subject with original lighting)
- A background image (target scene with different lighting)
- A mask (indicating the subject region in the foreground)

And produces a relit foreground that matches the background lighting.
"""

import argparse
import sys
import os
import torch
import numpy as np
from PIL import Image
import math
import safetensors.torch as sf
from torchvision import transforms

# Add paths
sys.path.append("SD15/FixDetails")
sys.path.append("SD15")
from detail_fixer import DetailsFixer

from diffusers import AutoencoderKL, UNet2DConditionModel, DDIMScheduler
from diffusers import StableDiffusionPipeline
from diffusers.models.attention_processor import AttnProcessor2_0
from transformers import CLIPTextModel, CLIPTokenizer
from ip_adapter import IPAdapterPlus


# ============================================================================
# Configuration
# ============================================================================

class Config:
    def __init__(self):
        # Model paths
        self.sd15_name = 'stablediffusionapi/realistic-vision-v51'
        self.model_path = "ckpt/SD15/model.safetensors"
        self.vqmodel_path = "ckpt/SD15/vqmodel"
        self.image_encoder_path = "ckpt/CLIP/models"
        self.ip_ckpt = 'ckpt/SD15/adapter.bin'

        # Generation settings
        self.image_width = 512
        self.image_height = 512
        self.num_samples = 1
        self.seed = 42
        self.steps = 25
        self.cfg = 3.5

        # Prompts
        self.positive_prompt = "harmonious, natural, photorealistic, seamless, homogeneous"
        self.negative_prompt = "lowres, bad anatomy, bad hands, cropped, worst quality"

        # Device
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ============================================================================
# Preprocessing Functions
# ============================================================================

def resize_and_pad(img, target_h, target_w):
    """Resize image to fit target size while maintaining aspect ratio, then pad"""
    h, w = img.shape[:2]
    scale = min(target_h / h, target_w / w)
    new_h, new_w = int(h * scale), int(w * scale)

    # Resize
    img_resized = np.array(Image.fromarray(img).resize((new_w, new_h), Image.LANCZOS))

    # Create padded canvas
    if len(img.shape) == 3:
        canvas = np.ones((target_h, target_w, img.shape[2]), dtype=img.dtype) * 127
    else:
        canvas = np.ones((target_h, target_w), dtype=img.dtype) * 127

    # Center the image
    y_offset = (target_h - new_h) // 2
    x_offset = (target_w - new_w) // 2
    canvas[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = img_resized

    return canvas, (y_offset, x_offset, new_h, new_w)


def resize_and_center_crop(image, target_width, target_height):
    """Resize and center crop image to exact target size (like original test.py)"""
    pil_image = Image.fromarray(image)
    original_width, original_height = pil_image.size
    scale_factor = max(target_width / original_width, target_height / original_height)
    resized_width = int(round(original_width * scale_factor))
    resized_height = int(round(original_height * scale_factor))
    resized_image = pil_image.resize((resized_width, resized_height), Image.LANCZOS)
    left = (resized_width - target_width) / 2
    top = (resized_height - target_height) / 2
    right = (resized_width + target_width) / 2
    bottom = (resized_height + target_height) / 2
    cropped_image = resized_image.crop((left, top, right, bottom))
    return np.array(cropped_image)


def process_images(fg_img, bg_img, mask_img, target_size=512):
    """Process foreground, background, and mask to the same size"""

    # Convert to numpy arrays
    fg = np.array(fg_img)
    bg = np.array(bg_img)
    mask = np.array(mask_img.convert('L'))

    # Force square dimensions (IP-Adapter position attention requires this)
    target_width = target_height = target_size

    # Resize and center crop all images to exact target size
    fg = resize_and_center_crop(fg, target_width, target_height)
    bg = resize_and_center_crop(bg, target_width, target_height)

    # Process mask
    mask_3ch = np.stack([mask, mask, mask], axis=2)
    mask_3ch = resize_and_center_crop(mask_3ch, target_width, target_height)
    mask = mask_3ch[:, :, 0]

    # Normalize mask to 0-1
    mask = mask.astype(np.float32) / 255.0
    if len(mask.shape) == 2:
        mask = mask[:, :, None]

    return fg, bg, mask, (target_height, target_width)


# ============================================================================
# Prompt Encoding
# ============================================================================

@torch.inference_mode()
def encode_prompt_inner(txt: str, tokenizer, text_encoder, device):
    """Encode text prompt"""
    max_length = tokenizer.model_max_length
    chunk_length = tokenizer.model_max_length - 2
    id_start = tokenizer.bos_token_id
    id_end = tokenizer.eos_token_id
    id_pad = id_end

    def pad(x, p, i):
        return x[:i] if len(x) >= i else x + [p] * (i - len(x))

    tokens = tokenizer(txt, max_length=max_length, padding="max_length", truncation=True, return_tensors="pt").input_ids
    token_ids = torch.tensor(tokens).to(device=device, dtype=torch.int64)
    conds = text_encoder(token_ids)[0]
    return conds


@torch.inference_mode()
def encode_prompt_pair(positive_prompt, negative_prompt, tokenizer, text_encoder, device):
    """Encode positive and negative prompts"""
    c = encode_prompt_inner(positive_prompt, tokenizer, text_encoder, device)
    uc = encode_prompt_inner(negative_prompt, tokenizer, text_encoder, device)

    c_len = float(len(c))
    uc_len = float(len(uc))
    max_count = max(c_len, uc_len)
    c_repeat = int(math.ceil(max_count / c_len))
    uc_repeat = int(math.ceil(max_count / uc_len))
    max_chunk = max(len(c), len(uc))

    c_emb = torch.cat([c] * c_repeat, dim=1)[:, :max_chunk]
    uc_emb = torch.cat([uc] * uc_repeat, dim=1)[:, :max_chunk]

    return c_emb, uc_emb


# ============================================================================
# Main Harmonization Function
# ============================================================================

@torch.inference_mode()
def harmonize(fg_path, bg_path, mask_path, output_path, config):
    """
    Harmonize foreground into background by relighting

    Args:
        fg_path: Path to foreground image (subject with original lighting)
        bg_path: Path to background image (target scene)
        mask_path: Path to mask (white=foreground, black=background)
        output_path: Path to save harmonized result
        config: Configuration object
    """

    print("\n" + "="*70)
    print("DreamLight Image Harmonization - Separate FG/BG")
    print("="*70)

    # ========================================================================
    # 1. Load Models
    # ========================================================================

    print("\n[1/6] Loading models...")

    # Load SD1.5 components
    print("  - Loading Stable Diffusion 1.5 components...")
    tokenizer = CLIPTokenizer.from_pretrained(config.sd15_name, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(config.sd15_name, subfolder="text_encoder")
    vae = AutoencoderKL.from_pretrained(config.sd15_name, subfolder="vae")
    unet = UNet2DConditionModel.from_pretrained(config.sd15_name, subfolder="unet", revision=None)

    # Modify UNet for IC-Light (add extra input channels)
    print("  - Modifying UNet for IC-Light...")
    unet_original_forward = unet.forward
    with torch.no_grad():
        new_conv_in = torch.nn.Conv2d(12, unet.conv_in.out_channels,
                                       unet.conv_in.kernel_size, unet.conv_in.stride,
                                       unet.conv_in.padding)
        new_conv_in.weight.zero_()
        new_conv_in.weight[:, :4, :, :].copy_(unet.conv_in.weight)
        new_conv_in.bias = unet.conv_in.bias
        unet.conv_in = new_conv_in

    def hooked_unet_forward(sample, timestep, encoder_hidden_states, **kwargs):
        c_concat = kwargs['cross_attention_kwargs']['concat_conds'].to(sample)
        c_concat = torch.cat([c_concat] * (sample.shape[0] // c_concat.shape[0]), dim=0)
        new_sample = torch.cat([sample, c_concat], dim=1)
        kwargs['cross_attention_kwargs'] = {}
        return unet_original_forward(new_sample, timestep, encoder_hidden_states, **kwargs)

    unet.forward = hooked_unet_forward

    # Load DreamLight weights
    print("  - Loading DreamLight weights...")
    sd_offset = sf.load_file(config.model_path)
    sd_origin = unet.state_dict()
    keys = sd_origin.keys()
    sd_merged = {k: sd_origin[k] * 0 + sd_offset['unet.' + k] for k in sd_origin.keys()}
    unet.load_state_dict(sd_merged, strict=True)
    del sd_offset, sd_origin, sd_merged, keys

    # Move to device
    print(f"  - Moving models to {config.device}...")
    text_encoder = text_encoder.to(device=config.device, dtype=torch.float16)
    vae = vae.to(device=config.device, dtype=torch.bfloat16)
    unet = unet.to(device=config.device, dtype=torch.float16)

    # Set attention processors
    unet.set_attn_processor(AttnProcessor2_0())
    vae.set_attn_processor(AttnProcessor2_0())

    # Setup scheduler
    scheduler = DDIMScheduler(
        num_train_timesteps=1000,
        beta_start=0.00085,
        beta_end=0.012,
        beta_schedule="scaled_linear",
        clip_sample=False,
        set_alpha_to_one=False,
        steps_offset=1,
    )

    # Create pipeline for IP-Adapter
    pipeline = StableDiffusionPipeline(
        vae=vae,
        text_encoder=text_encoder,
        tokenizer=tokenizer,
        unet=unet,
        scheduler=scheduler,
        safety_checker=None,
        requires_safety_checker=False,
        feature_extractor=None,
        image_encoder=None
    )

    # Load IP-Adapter
    print("  - Loading IP-Adapter...")
    ip_model = IPAdapterPlus(pipeline, config.image_encoder_path, config.ip_ckpt, config.device, num_tokens=16)

    # Load SFF
    print("  - Loading Spectral Foreground Fixer...")
    sff = DetailsFixer(model_path=config.vqmodel_path, device=config.device)

    # ========================================================================
    # 2. Load Images
    # ========================================================================

    print("\n[2/6] Loading images...")

    fg_img = Image.open(fg_path).convert('RGB')
    bg_img = Image.open(bg_path).convert('RGB')
    mask_img = Image.open(mask_path).convert('L')

    # Process images to same size
    fg, bg, mask, (h, w) = process_images(fg_img, bg_img, mask_img, config.image_height)

    print(f"  - Foreground: {fg.shape} from {fg_path}")
    print(f"  - Background: {bg.shape} from {bg_path}")
    print(f"  - Mask: {mask.shape} from {mask_path}")
    print(f"  - Working resolution: {h}x{w}")

    # ========================================================================
    # 3. Prepare Conditioning
    # ========================================================================

    print("\n[3/6] Preparing conditioning inputs...")

    # Prepare foreground (masked)
    fg_masked = fg.astype(np.float32) * mask + 127.0 * (1.0 - mask)
    fg_masked = np.clip(fg_masked, 0, 255).astype(np.uint8)
    fg_tensor = torch.from_numpy(fg_masked).float() / 127.5 - 1.0  # [-1, 1]
    fg_tensor = fg_tensor.permute(2, 0, 1).unsqueeze(0).to(config.device)

    # Prepare background (inverse masked)
    bg_masked = bg.astype(np.float32) * (1.0 - mask) + 127.0 * mask
    bg_masked = np.clip(bg_masked, 0, 255).astype(np.uint8)
    bg_tensor = torch.from_numpy(bg_masked).float() / 127.5 - 1.0  # [-1, 1]
    bg_tensor = bg_tensor.permute(2, 0, 1).unsqueeze(0).to(config.device)

    # Encode to latent space
    fg_latent = vae.encode(fg_tensor.to(dtype=torch.bfloat16)).latent_dist.sample() * vae.config.scaling_factor
    bg_latent = vae.encode(bg_tensor.to(dtype=torch.bfloat16)).latent_dist.sample() * vae.config.scaling_factor

    # Prepare concat conditioning for IC-Light
    concat_conds = torch.cat([fg_latent, bg_latent], dim=1)  # [B, 8, H/8, W/8]

    # ========================================================================
    # 4. Encode Prompts
    # ========================================================================

    print("\n[4/6] Encoding prompts...")

    cond, uncond = encode_prompt_pair(
        config.positive_prompt,
        config.negative_prompt,
        tokenizer,
        text_encoder,
        config.device
    )

    # Prepare IP-Adapter conditioning (use background for lighting reference)
    ip_mask = torch.from_numpy(mask).permute(2, 0, 1).unsqueeze(0).to(config.device)
    ip_mask_downsampled = torch.nn.functional.interpolate(ip_mask, size=(h//16, w//16), mode='nearest')
    ip_mask_flat = ip_mask_downsampled.flatten(2).transpose(1, 2)[:, :, 0:1]  # [B, L, 1]

    # Get CLIP embeddings from background
    bg_pil = Image.fromarray(bg)
    ip_image_embeds, uncond_ip_image_embeds = ip_model.get_image_embeds(bg_pil)
    # Concatenate conditional and unconditional for CFG
    ip_image_embeds = torch.cat([uncond_ip_image_embeds, ip_image_embeds], dim=0)

    # ========================================================================
    # 5. Run Diffusion
    # ========================================================================

    print("\n[5/6] Running diffusion relighting...")
    print(f"  - Steps: {config.steps}, CFG: {config.cfg}, Seed: {config.seed}")

    # Set seed
    generator = torch.Generator(device=config.device).manual_seed(config.seed)

    # Prepare latent noise
    latents = torch.randn(
        (1, 4, h // 8, w // 8),
        generator=generator,
        device=config.device,
        dtype=torch.float16
    )

    # Set timesteps
    scheduler.set_timesteps(config.steps)
    latents = latents * scheduler.init_noise_sigma

    # Diffusion loop
    for i, t in enumerate(scheduler.timesteps):
        # Expand latents for classifier-free guidance
        latent_model_input = torch.cat([latents] * 2)
        latent_model_input = scheduler.scale_model_input(latent_model_input, t)

        # Concatenate text embeddings
        text_embeddings = torch.cat([uncond, cond])

        # Predict noise
        noise_pred = unet(
            latent_model_input,
            t,
            encoder_hidden_states=text_embeddings,
            cross_attention_kwargs={
                'concat_conds': concat_conds,
                'ip_adapter_masks': ip_mask_flat,
                'ip_adapter_image_embeds': ip_image_embeds,
                'ip_adapter_h': h // 16,
                'ip_adapter_w': w // 16,
            }
        ).sample

        # Classifier-free guidance
        noise_pred_uncond, noise_pred_cond = noise_pred.chunk(2)
        noise_pred = noise_pred_uncond + config.cfg * (noise_pred_cond - noise_pred_uncond)

        # Compute previous noisy sample
        latents = scheduler.step(noise_pred, t, latents).prev_sample

    # Decode latents
    latents = latents.to(dtype=torch.bfloat16) / vae.config.scaling_factor
    image = vae.decode(latents).sample
    image = (image / 2 + 0.5).clamp(0, 1)
    relit_result = (image[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)

    # ========================================================================
    # 6. Apply SFF
    # ========================================================================

    print("\n[6/6] Applying SFF refinement...")

    # SFF expects: original foreground, relit result, mask
    final_result = sff(fg, relit_result, (mask * 255).astype(np.uint8))

    # ========================================================================
    # 7. Save Result
    # ========================================================================

    Image.fromarray(final_result).save(output_path)

    print("\n" + "="*70)
    print("✓ Harmonization complete!")
    print(f"  Output saved to: {output_path}")
    print("="*70 + "\n")


# ============================================================================
# CLI
# ============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DreamLight Image Harmonization (Separate FG/BG)")
    parser.add_argument("--foreground", "-f", required=True, help="Path to foreground image")
    parser.add_argument("--background", "-b", required=True, help="Path to background image")
    parser.add_argument("--mask", "-m", required=True, help="Path to mask image (white=foreground)")
    parser.add_argument("--output", "-o", required=True, help="Path to save output")
    parser.add_argument("--steps", type=int, default=25, help="Number of diffusion steps")
    parser.add_argument("--cfg", type=float, default=3.5, help="Classifier-free guidance scale")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")

    args = parser.parse_args()

    # Create config
    config = Config()
    config.steps = args.steps
    config.cfg = args.cfg
    config.seed = args.seed

    # Run harmonization
    harmonize(args.foreground, args.background, args.mask, args.output, config)
