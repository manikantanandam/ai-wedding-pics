#!/usr/bin/env python3
"""Train one SDXL DreamBooth-LoRA per person via the diffusers example trainer.

Expects outputs/lora_data/<person>/ from prep_lora_photos.py. Writes
<out>/<person>.safetensors (default: loras/). Resumes from the latest checkpoint
if the run is restarted, so a Kaggle timeout loses at most --checkpoint-every steps.
"""
import argparse
import subprocess
import sys
import urllib.request
from pathlib import Path

from convert_lora_to_kohya import convert_file

REPO_ROOT = Path(__file__).resolve().parent.parent
TRAINER_URL = (
    "https://raw.githubusercontent.com/huggingface/diffusers/v{version}"
    "/examples/dreambooth/train_dreambooth_lora_sdxl.py"
)
BASE_MODEL = "stabilityai/stable-diffusion-xl-base-1.0"  # diffusers format, downloaded to the HF cache
VAE = "madebyollin/sdxl-vae-fp16-fix"  # stock SDXL VAE overflows in fp16
DEFAULT_STEPS = {"lavanya": 1500, "manikanta": 1000}  # ~4s/step on a T4; manikanta has fewer photos
FALLBACK_STEPS = 1500


def fetch_trainer(dest: Path) -> Path:
    """Download the trainer matching the installed diffusers, so script and library agree."""
    import diffusers

    url = TRAINER_URL.format(version=diffusers.__version__)
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading trainer from {url}")
        urllib.request.urlretrieve(url, dest)
    return dest


def train_person(person: str, args: argparse.Namespace) -> None:
    data_dir = args.data / person
    if not any(data_dir.glob("*.jpg")):
        sys.exit(f"no training images in {data_dir}, run scripts/prep_lora_photos.py first")

    work_dir = args.work / person
    steps = args.steps or DEFAULT_STEPS.get(person, FALLBACK_STEPS)
    # The trainer opens every file in the data dir as an image, so stage only the .jpgs
    # (symlinks; the Kaggle dataset dir is read-only and also holds the caption .txt files).
    images = sorted(data_dir.glob("*.jpg"))
    staged = args.work / "images" / person
    staged.mkdir(parents=True, exist_ok=True)
    for img in images:
        link = staged / img.name
        if not link.exists():
            link.symlink_to(img.resolve())
    cmd = [
        sys.executable, "-m", "accelerate.commands.launch", "--num_processes=1", "--mixed_precision=fp16",
        str(fetch_trainer(args.work / "train_dreambooth_lora_sdxl.py")),
        f"--pretrained_model_name_or_path={BASE_MODEL}",
        f"--pretrained_vae_model_name_or_path={VAE}",
        f"--instance_data_dir={staged}",
        "--instance_prompt=photo of sks_" + person,
        f"--output_dir={work_dir}",
        "--resolution=1024",
        "--train_batch_size=1",
        "--gradient_accumulation_steps=1",
        "--gradient_checkpointing",
        "--use_8bit_adam",
        "--mixed_precision=fp16",
        f"--rank={args.rank}",
        f"--learning_rate={args.lr}",
        "--lr_scheduler=constant",
        "--lr_warmup_steps=0",
        f"--max_train_steps={steps}",
        f"--checkpointing_steps={args.checkpoint_every}",
        "--resume_from_checkpoint=latest",
        "--seed=42",
    ]
    print(f"[{person}] training {steps} steps on {len(images)} images")
    subprocess.run(cmd, check=True)

    args.out.mkdir(parents=True, exist_ok=True)
    final = args.out / f"{person}.safetensors"
    (work_dir / "pytorch_lora_weights.safetensors").replace(final)
    convert_file(str(final))  # ComfyUI ignores diffusers-format LoRA keys
    print(f"[{person}] saved {final}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--people", nargs="+", default=["lavanya", "manikanta"])
    ap.add_argument("--data", type=Path, default=REPO_ROOT / "outputs" / "lora_data")
    ap.add_argument("--work", type=Path, default=REPO_ROOT / "outputs" / "lora_runs",
                    help="checkpoints and the downloaded trainer script")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "loras")
    ap.add_argument("--steps", type=int, default=None, help="optimizer steps for every person (default: per-person DEFAULT_STEPS)")
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--checkpoint-every", type=int, default=250)
    args = ap.parse_args()

    for person in args.people:
        train_person(person, args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
