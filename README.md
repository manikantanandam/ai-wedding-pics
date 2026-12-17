# AI Wedding Album Pipeline

Self-built AI image generation for a wedding album, instead of a studio reusing
Photoshop templates. Every album image is generated individually from its own
config, with the actual lavanya/manikanta faces exactly matched into fantasy/stylized
scenes — not generic AI art.

Full design rationale, research findings, and operational gotchas live in
[`docs/architecture-plan.md`](docs/architecture-plan.md).

GitHub: https://github.com/manikantanandam/ai-wedding-pics (private)

## Approach

- **Face fidelity (non-negotiable):** per-person SDXL LoRA (trained once) +
  **InstantID** (identity-guided generation) + **ReActor** (final exact-match
  face swap) + **FaceDetailer** (blends the swap into the scene).
- **Tooling:** ComfyUI node-based workflows, not raw diffusers scripts.
- **Per-image config:** one YAML file per album image (`configs/images/<id>.yaml`)
  describing that image's prompt, face refs, LoRAs, weights, mode, status.
- **Compute:** Kaggle (~30 GPU-hrs/week, T4x2) is primary; Lightning.ai for
  interactive dev without burning Kaggle quota; Colab as opportunistic fallback.
  GitHub Actions is **not** used for generation (its free runners have no GPU).
- **Model storage:** big foundation weights (SDXL, InstantID, ReActor, etc.) are
  **never committed to git** — GitHub Free's LFS caps files at 2GB and 10GiB/month
  bandwidth, nowhere near enough. Instead `models/manifest.yaml` lists their
  Hugging Face sources, `scripts/fetch_models.py` downloads them once, and the
  resulting environment gets saved as a **Kaggle Dataset** for instant reuse in
  future sessions. Only the small, self-trained LoRA files are small enough to
  reasonably live in git.
- **Avoiding wasted GPU time:** every config has a `mode` (`draft` = cheap/fast
  for checking composition, `final` = full quality) and a `status`
  (`pending`/`approved`/`needs_rework`). `scripts/run_batch.py` hashes each
  config + its referenced files and skips anything unchanged or already
  `approved`, and writes progress incrementally so a Kaggle session timeout
  never loses more than the one in-flight image.

## Repo layout

```
configs/images/<id>.yaml      one feature-flag file per album image
source_photos/                hero face refs + raw pose refs
source_photos/lora_training/  lavanya/, manikanta/ — per-person photo sets for LoRA training
loras/                        trained lavanya/manikanta .safetensors (trained; gitignored)
models/manifest.yaml          HF repo/filename/revision/sha256 for each big model (no binaries)
workflows/                    ComfyUI workflow JSON (image_sdxl_simple.json = SDXL + LoRA test graph; fantasy_scene.json = full pipeline, hand-written and untested — see Phase 2)
scripts/                      fetch_models.py, comfy_client.py, run_batch.py,
                              prep_lora_photos.py, train_lora.py
notebooks/                    kaggle_bootstrap.ipynb
outputs/                      generated images + manifest.json + lora_data/ (gitignored)
```

## What's been done

- Repo scaffolded and pushed to GitHub (private), as above.
- `configs/images/001.yaml` — working sample of the per-image config schema.
- `models/manifest.yaml` — real Hugging Face sources filled in for SDXL base,
  InstantID (ip-adapter + ControlNetModel + antelopev2), ReActor
  (inswapper_128.onnx + buffalo_l), FaceDetailer's face_yolov8m bbox model, and
  an optional OpenPose ControlNet. **Verified on Kaggle (2026-12-04)**: every
  non-optional source downloads. Two sources that were wrong when first written
  were replaced with working third-party mirrors: antelopev2 now comes from
  `DIAMONIK7777/antelopev2` and buffalo_l from `public-data/insightface`
  (both as per-file `.onnx` entries). The optional OpenPose entry has not
  been downloaded yet. `sha256` and most `revision` pins are still
  `null`/`main` — **TODO** (warnings in the fetch output list each file).
- `scripts/fetch_models.py` — downloads manifest entries via `huggingface_hub`,
  verifies sha256 when present, unzips archive entries. Written and
  run on Kaggle against real Hugging Face (see manifest note above). It stops
  at the first failed entry; `--skip-optional` skips OpenPose.
- `scripts/comfy_client.py` — ComfyUI HTTP API client (queue/poll/download).
- `scripts/run_batch.py` — batch runner with the hash/status skip-logic and
  draft/final mode handling described above. Logic unit-tested in an isolated
  venv (hash computation + all four pending/approved/changed/needs_rework
  states); not yet run against a live ComfyUI instance.
- `scripts/prep_lora_photos.py` — run locally. Face-detects each photo in
  `source_photos/lora_training/<person>/` (insightface `buffalo_l`), writes a
  1024×1024 head-and-shoulders crop + `photo of sks_<person>` caption to
  `outputs/lora_data/<person>/`, and skips no-face / multi-face / tiny /
  blurry / near-duplicate shots, listed in `outputs/lora_data/report.txt`.
  Run locally on the real photos: kept 30 of 44 lavanya and 15 of 20 manikanta.
- `scripts/train_lora.py` — wraps the diffusers SDXL DreamBooth-LoRA trainer
  (downloaded to match the installed diffusers version), one LoRA per person,
  fixed step counts (lavanya 1500, manikanta 1000; `--steps` overrides) so time
  doesn't grow with photo count, rank 32, batch 1, fp16 + 8-bit Adam for 16GB
  GPUs, single process, checkpoint/resume every 250 steps. Stages only the
  `.jpg` files for the trainer (it ignores the caption `.txt`s and uses one
  instance prompt). Writes `loras/<person>.safetensors`. Needs a GPU, so it
  runs on Kaggle (~4s/step on a T4). Gotchas hit there: unpin diffusers
  (0.31 breaks with new transformers) and `pip uninstall -y torchao` (Kaggle's
  0.10 breaks peft). Training finished; `loras/lavanya.safetensors` and `loras/manikanta.safetensors` exist.
- `notebooks/kaggle_bootstrap.ipynb` section 3b — mounts the LoRA-data
  Dataset, trains, frees the diffusers SDXL cache, copies LoRAs into ComfyUI.
- Training photos are in `source_photos/lora_training/{lavanya,manikanta}/` (44 + 20)
  and gitignored.
- `notebooks/kaggle_bootstrap.ipynb` — clones ComfyUI, installs the InstantID /
  ReActor / Impact-Pack(+Subpack) custom nodes, runs `fetch_models.py`, starts
  ComfyUI, and tunnels it out via `cloudflared` so the UI is reachable in a
  browser. **Unverified end-to-end** — written from documented conventions, not
  run on a real Kaggle session yet; custom-node install steps may need small
  fixes once actually run.

## What's pending

- **Fix the LoRAs on HF (blocker for every new session).** The LoRAs on HF
  (`nanirocks125/wedding-loras`) are in diffusers key format, which ComfyUI
  silently ignores ("lora key not loaded"). Run
  `scripts/convert_lora_to_kohya.py` on both files (writes Kohya keys, no
  retraining) and re-upload via notebook U7. Verified on Kaggle 2026-12-17:
  converted LoRAs give a consistent lavanya face and a reasonably consistent
  manikanta; `train_lora.py` now converts automatically after training.
- **Full workflow tuning** (`workflows/fantasy_scene.json` runs end to end on
  a T4 in ~95 s at 832x1216, but is untested for quality). Findings from 4
  variants: without `image_kps` InstantID forces a face-filling close-up of the
  lavanya only. Feeding `image_kps` a grey canvas with the hero photo pasted
  small (~300px at x=110,y=420 on 832x1216) gives a full-body couple shot
  (best). Lowering InstantID weight (0.5/0.35) or using a wide prompt with
  InstantID on dropped the manikanta. No InstantID = good couple composition but
  tiny faces. Next: add a `Load Pose` node -> `image_kps` (build the canvas in
  `run_batch.py`), keep weight 0.8 + couple prompt, try more seeds, and use
  `ReActorFaceSwap Manikanta` for the manikanta's identity. Test LoRA names must be
  the converted files; the committed workflow still says `lavanya.safetensors`.
- **Filling in the manifest's `sha256`/`revision` pins** (sources are verified,
  pins are not) and downloading the optional OpenPose model if needed.
- **Saving a Kaggle Dataset** of the installed environment so later sessions
  skip reinstalling everything.
- **Lightning.ai workspace** for iterating without spending Kaggle quota.
- **Actually generating and reviewing album images** (depends on everything
  above).

## Next step-by-step actions

1. Photos and LoRAs: trained, but convert/re-upload them first (see What's
   pending), then test with `workflows/image_sdxl_simple.json` in ComfyUI.
2. Open a Kaggle notebook, enable **GPU + Internet** in its settings, and
   open/upload `notebooks/kaggle_bootstrap.ipynb` (or just `git clone` this
   repo from inside a fresh notebook).
3. Run the notebook's cells in order through "Start ComfyUI" and the
   `cloudflared` tunnel cell; open the printed `https://*.trycloudflare.com`
   URL in a browser.
4. In the ComfyUI UI, build the pipeline graph by hand: Load SDXL checkpoint →
   prompt → InstantID (fed a hero face photo) → KSampler → VAE Decode →
   ReActor → FaceDetailer → Save Image. Test-generate one image.
5. Export it with ComfyUI's **Save (API Format)**, save as
   `workflows/fantasy_scene.json` in this repo, commit it. If your node titles
   differ from `Positive Prompt` / `Negative Prompt` / `KSampler` /
   `InstantID Apply` / `FaceDetailer` / `Empty Latent Image` /
   `ReActorFaceSwap`, update `NODE_FIELD_MAP` in `scripts/run_batch.py` to match.
6. (optional) Retrain a LoRA via notebook section 3b if the test output is weak.
7. Run `python scripts/run_batch.py --comfy-url http://127.0.0.1:8188` from
   inside the Kaggle session to generate `configs/images/001.yaml` in draft
   mode, check the result, iterate, then flip it to `mode: final` and
   `status: approved` once happy.
8. Before the Kaggle session's ~9–12h cap: **Save Version → Output tab → New
   Dataset**, so the next session can skip reinstalling (set
   `CACHE_DATASET_PATH` in the notebook to point at it).
9. Add more `configs/images/<id>.yaml` files for the rest of the album and
   repeat step 7 per image.
