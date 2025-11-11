from safetensors.torch import safe_open
from collections import defaultdict
import re
ckpt_path = "/workspace/DreamLight/ckpts/SD15/vqmodel/diffusion_pytorch_model.safetensors"   # or your actual file name

def infer_config(path):
    with safe_open(path, framework="pt") as f:
        keys = list(f.keys())

        # --- latent channels from quant/post-quant convs (2*latent, 2*latent, 1, 1)
        # If quant_conv exists:
        latent_channels = None
        for k in keys:
            if k.endswith("quant_conv.weight"):
                s = f.get_tensor(k).shape  # (2*latent, 2*latent, 1, 1)
                latent_channels = s[0] // 2
                break
        # Fallback: use decoder.conv_in (C_out, latent, 3, 3)
        if latent_channels is None:
            for k in keys:
                if k.endswith("decoder.conv_in.weight"):
                    latent_channels = f.get_tensor(k).shape[1]
                    break

        # --- out/extra channels from final conv
        # decoder.conv_out.weight shape = (out_total, in_C, 3, 3)
        out_total = None
        for k in keys:
            if k.endswith("decoder.conv_out.weight"):
                out_total = f.get_tensor(k).shape[0]
                break
        # Assume RGB output; extra = out_total - 3
        out_channels = 3
        extra_channels = out_total - out_channels if out_total is not None else 0
        if extra_channels < 0:
            extra_channels = 0  # safety

        # --- gather encoder/decoder block channels and layer counts
        enc_block_out = defaultdict(list)   # block_idx -> list of out_channels for its resnets
        dec_block_out = defaultdict(list)

        enc_layers_per_block = defaultdict(int)
        dec_layers_per_block = defaultdict(int)

        enc_block_re = re.compile(r"^encoder\.down_blocks\.(\d+)\.resnets\.(\d+)\.conv1\.weight$")
        dec_block_re = re.compile(r"^decoder\.up_blocks\.(\d+)\.resnets\.(\d+)\.conv1\.weight$")

        with safe_open(path, framework="pt") as f2:
            for k in keys:
                m = enc_block_re.match(k)
                if m:
                    bi = int(m.group(1)); ri = int(m.group(2))
                    w = f2.get_tensor(k)
                    enc_block_out[bi].append(w.shape[0])   # conv1 out channels
                    enc_layers_per_block[bi] += 1
                m = dec_block_re.match(k)
                if m:
                    bi = int(m.group(1)); ri = int(m.group(2))
                    w = f2.get_tensor(k)
                    dec_block_out[bi].append(w.shape[0])
                    dec_layers_per_block[bi] += 1

        # summarize per-block out_channels by taking the modal (or max) value for stability
        def summarize(block_dict):
            # sort by block index
            out = []
            for i in sorted(block_dict.keys()):
                chans = block_dict[i]
                if len(chans) == 0:
                    continue
                # Many decoders keep constant width within a block; pick the max (robust)
                out.append(max(chans))
            return tuple(out)

        down_block_out_channels = summarize(enc_block_out)
        up_block_out_channels   = summarize(dec_block_out)

        # layers per block: ensure consistent tuple (use max per block)
        def summarize_layers(ldict):
            out = []
            for i in sorted(ldict.keys()):
                out.append(ldict[i])
            # many VAE decoders/encoders use the same layers_per_* for all blocks; pick the mode
            if out:
                from statistics import mode
                m = mode(out)
                return m
            return 2  # fallback
        layers_per_down_block = summarize_layers(enc_layers_per_block)
        layers_per_up_block   = summarize_layers(dec_layers_per_block)

        # fallbacks in case encoder keys are absent in the ckpt
        if not down_block_out_channels:
            # common pattern for asymmetric VAEs aligned with your dump (base width 768)
            down_block_out_channels = (128, 256, 512, 768)
        if not up_block_out_channels:
            up_block_out_channels = (128, 256, 512, 768)

        return {
            "latent_channels": latent_channels or 4,
            "out_channels": out_channels,
            "extra_channels": extra_channels,
            "down_block_out_channels": down_block_out_channels,
            "up_block_out_channels": up_block_out_channels,
            "layers_per_down_block": layers_per_down_block,
            "layers_per_up_block": layers_per_up_block,
        }

cfg = infer_config(ckpt_path)
print("INFERRED CONFIG:", cfg)