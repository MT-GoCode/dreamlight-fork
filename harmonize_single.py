#!/usr/bin/env python3
"""
Single Image Harmonization using DreamLight

Relight a foreground that was pasted onto a background to make it look natural.

Usage:
    python harmonize_single.py --input composite.png --mask mask.png --output harmonized.png

Input Requirements:
    - input: RGB composite image (foreground pasted onto background)
    - mask: Binary mask (white=foreground to relight, black=background reference)

Output:
    - Harmonized image where foreground lighting matches the background
"""

import os
import sys
import argparse
import cv2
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
        self.prompt = "harmonious, natural, photorealistic, seamless, homogeneous"
        self.negative_prompt = "low resolution, bad anatomy, bad hands, cropped, worst quality"

        # Device
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================================
# Helper Functions
# ============================================================================

def resize_and_center_crop(image, target_width, target_height):
    """Resize and center crop image to target dimensions"""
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


def resize_and_center_crop_mask(image, target_width, target_height):
    """Resize and center crop mask to target dimensions"""
    image = np.squeeze(image) * 255
    image = image.astype(np.uint8)
    pil_image = Image.fromarray(image).convert('RGB')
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


def numpy2pytorch_new(imgs):
    """Convert numpy images to pytorch tensors"""
    transform1 = transforms.ToTensor()
    transform2 = transforms.Normalize((.5,.5,.5), (.5,.5,.5))
    hs = []
    for img in imgs:
        h = transform1(img)
        h = transform2(h)
        hs.append(h)
    h = torch.stack(hs, dim=0)
    return h


def pytorch2numpy_new(imgs, quant=True):
    """Convert pytorch tensors to numpy images"""
    if quant:
        results = []
        for img in imgs:
            img = img * 0.5 + 0.5
            img = img.movedim(0, -1) * 255
            img = img.clamp(0, 255)
            img = img.detach().float().cpu().numpy().astype(np.uint8)
            results.append(img)
    else:
        results = []
        for img in imgs:
            img = img * 0.5 + 0.5
            img = img.movedim(0, -1)
            img = img.clamp(0, 1)
            img = img.detach().float().cpu().numpy().astype(np.float32)
            results.append(img)
    return results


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

    c = torch.cat([c] * c_repeat, dim=0)[:max_chunk]
    uc = torch.cat([uc] * uc_repeat, dim=0)[:max_chunk]

    c = torch.cat([p[None, ...] for p in c], dim=1)
    uc = torch.cat([p[None, ...] for p in uc], dim=1)

    return c, uc


# ============================================================================
# Main Harmonization Pipeline
# ============================================================================

def harmonize_image(composite_path, mask_path, output_path, config):
    """
    Harmonize a composite image by relighting the foreground to match the background.

    Args:
        composite_path: Path to composite image (RGB)
        mask_path: Path to mask (white=foreground, black=background)
        output_path: Path to save harmonized result
        config: Configuration object
    """

    print("\n" + "="*70)
    print("DreamLight Single Image Harmonization")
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

    # Create pipeline
    ddim_scheduler = DDIMScheduler(
        num_train_timesteps=1000,
        beta_start=0.00085,
        beta_end=0.012,
        beta_schedule="scaled_linear",
        clip_sample=False,
        set_alpha_to_one=False,
        steps_offset=1,
    )

    t2i_pipe = StableDiffusionPipeline(
        vae=vae,
        text_encoder=text_encoder,
        tokenizer=tokenizer,
        unet=unet,
        scheduler=ddim_scheduler,
        safety_checker=None,
        requires_safety_checker=False,
        feature_extractor=None,
        image_encoder=None
    )

    # Load IP-Adapter
    print("  - Loading IP-Adapter...")
    ip_model = IPAdapterPlus(t2i_pipe, config.image_encoder_path, config.ip_ckpt,
                             config.device, num_tokens=16)

    # Load SFF
    print("  - Loading Spectral Foreground Fixer...")
    detail_fixer = DetailsFixer(model_path=config.vqmodel_path, device=config.device)

    # ========================================================================
    # 2. Load and Prepare Images
    # ========================================================================

    print("\n[2/6] Loading images...")

    # Load composite image
    composite = cv2.imread(composite_path)
    if composite is None:
        raise ValueError(f"Failed to load composite image: {composite_path}")
    composite = cv2.cvtColor(composite, cv2.COLOR_BGR2RGB)
    print(f"  - Composite: {composite.shape} from {composite_path}")

    # Load mask
    mask_raw = cv2.imread(mask_path, 0)
    if mask_raw is None:
        raise ValueError(f"Failed to load mask: {mask_path}")
    mask_raw = np.expand_dims(mask_raw, axis=-1) / 255.0
    print(f"  - Mask: {mask_raw.shape} from {mask_path}")

    # ========================================================================
    # 3. Preprocess
    # ========================================================================

    print("\n[3/6] Preprocessing...")

    # Resize to 512x512
    fg = resize_and_center_crop(composite, config.image_width, config.image_height)
    bg = resize_and_center_crop(composite, config.image_width, config.image_height)
    matting = resize_and_center_crop_mask(mask_raw, config.image_width, config.image_height)

    # Create binary mask array
    matting_array = np.zeros(matting.shape[:2])
    matting_array[matting[:, :, 0] > 128] = 1
    matting_array = np.uint8(matting_array * 255)

    # Save original foreground
    fg_array = fg.copy()

    # Prepare mask tensor
    matting_tensor = numpy2pytorch_new([matting/255]).to(device=vae.device, dtype=vae.dtype)
    matting_tensor = matting_tensor * 0.5 + 0.5
    matting_tensor = torch.mean(matting_tensor, dim=1, keepdim=True)

    # Prepare concatenated conditions
    concat_conds = numpy2pytorch_new([fg, bg]).to(device=vae.device, dtype=vae.dtype)
    concat_conds[0] = matting_tensor * concat_conds[0]
    concat_conds[1] = (1 - matting_tensor) * concat_conds[1]

    # For visualization
    fg_vis, bg_vis = pytorch2numpy_new(concat_conds)

    # Encode through VAE
    concat_conds = vae.encode(concat_conds).latent_dist.mode() * vae.config.scaling_factor
    concat_conds = torch.cat([c[None, ...] for c in concat_conds], dim=1)

    # Prepare background for IP-Adapter
    pil_bg = Image.fromarray(bg_vis).convert("RGB")

    # ========================================================================
    # 4. Encode Prompts
    # ========================================================================

    print("\n[4/6] Encoding prompts...")
    conds, unconds = encode_prompt_pair(
        positive_prompt=config.prompt,
        negative_prompt=config.negative_prompt,
        tokenizer=tokenizer,
        text_encoder=text_encoder,
        device=config.device
    )

    # ========================================================================
    # 5. Run Diffusion (Relighting)
    # ========================================================================

    print("\n[5/6] Running diffusion relighting...")
    print(f"  - Steps: {config.steps}, CFG: {config.cfg}, Seed: {config.seed}")

    rng = torch.Generator(device=config.device).manual_seed(config.seed)

    with torch.no_grad():
        latents = ip_model.generate_new(
            pil_image=pil_bg,
            prompt_embeds=conds,
            negative_prompt_embeds=unconds,
            width=config.image_width,
            height=config.image_height,
            num_inference_steps=config.steps,
            num_images_per_prompt=config.num_samples,
            generator=rng,
            output_type='latent',
            guidance_scale=config.cfg,
            cross_attention_kwargs={'concat_conds': concat_conds},
            matting=matting_tensor,
        ).to(vae.dtype) / vae.config.scaling_factor

        pixels = vae.decode(latents).sample

    pixels = pytorch2numpy_new(pixels, quant=False)

    # ========================================================================
    # 6. Apply SFF Refinement
    # ========================================================================

    print("\n[6/6] Applying SFF refinement...")

    for i, p in enumerate(pixels):
        relit_uint8 = np.uint8(p * 255)
        refined = detail_fixer.run_mixres(fg_array, relit_uint8, matting_array)
        pixels[i] = refined

    # ========================================================================
    # Save Result
    # ========================================================================

    result = pixels[0]
    result_bgr = cv2.cvtColor(result, cv2.COLOR_RGB2BGR)
    cv2.imwrite(output_path, result_bgr)

    print("\n" + "="*70)
    print(f"✓ Harmonization complete!")
    print(f"  Output saved to: {output_path}")
    print("="*70 + "\n")


# ============================================================================
# CLI
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Harmonize composite images using DreamLight",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    parser.add_argument("--input", required=True, help="Input composite image (RGB)")
    parser.add_argument("--mask", required=True, help="Foreground mask (white=foreground, black=background)")
    parser.add_argument("--output", required=True, help="Output path for harmonized image")

    parser.add_argument("--steps", type=int, default=25, help="Diffusion steps (default: 25)")
    parser.add_argument("--cfg", type=float, default=3.5, help="Guidance scale (default: 3.5)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")

    args = parser.parse_args()

    # Check inputs exist
    if not os.path.exists(args.input):
        print(f"Error: Input image not found: {args.input}")
        return 1
    if not os.path.exists(args.mask):
        print(f"Error: Mask image not found: {args.mask}")
        return 1

    # Create config
    config = Config()
    config.steps = args.steps
    config.cfg = args.cfg
    config.seed = args.seed

    # Run harmonization
    try:
        harmonize_image(args.input, args.mask, args.output, config)
        return 0
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
