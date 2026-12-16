#!/usr/bin/env python3
"""Convert a diffusers-format SDXL LoRA to the Kohya key layout ComfyUI loads.

diffusers saves `unet.<module>.lora.down.weight` (or `.lora_A.weight`); ComfyUI drops
those ("lora key not loaded") and the LoRA silently does nothing. Kohya layout is
`lora_unet_<module with dots -> underscores>.lora_down.weight` plus an `.alpha` per module.
Usage: convert_lora_to_kohya.py in.safetensors [out.safetensors]  (default: overwrite in place)
"""
import sys

import torch
from safetensors.torch import load_file, save_file

SUFFIXES = {
    ".lora.down.weight": "lora_down", ".lora_A.weight": "lora_down",
    ".lora.up.weight": "lora_up", ".lora_B.weight": "lora_up",
}


def convert(state: dict) -> dict:
    out, skipped = {}, []
    for key, tensor in state.items():
        if key.startswith("lora_unet_"):  # already Kohya
            out[key] = tensor
            continue
        for suffix, kind in SUFFIXES.items():
            if key.startswith("unet.") and key.endswith(suffix):
                name = "lora_unet_" + key[len("unet."):-len(suffix)].replace(".", "_")
                out[f"{name}.{kind}.weight"] = tensor
                if kind == "lora_down":
                    out[f"{name}.alpha"] = torch.tensor(float(tensor.shape[0]))  # alpha = rank -> scale 1
                break
        else:
            skipped.append(key)
    if skipped:
        print(f"skipped {len(skipped)} non-unet keys, e.g. {skipped[0]}")
    return out


def convert_file(src: str, dst: str | None = None) -> None:
    out = convert(load_file(src))
    save_file(out, dst or src)
    print(f"{src}: {len(out)} tensors written to {dst or src}")


if __name__ == "__main__":
    convert_file(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
