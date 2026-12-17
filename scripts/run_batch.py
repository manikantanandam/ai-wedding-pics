#!/usr/bin/env python3
"""Batch-generate album images from configs/images/*.yaml, skipping anything already
done (see plan: Rework & resource-avoidance strategy). Resumable — the manifest is
written after every image, so a Kaggle session timeout only loses the in-flight image.
"""
import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path

import yaml

from comfy_client import ComfyUIClient

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIGS_DIR = REPO_ROOT / "configs" / "images"
OUTPUTS_DIR = REPO_ROOT / "outputs"
MANIFEST_PATH = OUTPUTS_DIR / "manifest.json"

# TODO: once Phase 2 exports a real workflow graph into workflows/, update this to
# match its actual node titles. Keys are the config fields this script understands;
# values are (node title in the workflow JSON, input name on that node).
WORKFLOW_FILE = REPO_ROOT / "workflows" / "fantasy_scene.json"
NODE_FIELD_MAP = {
    "prompt": ("Positive Prompt", "text"),
    "negative_prompt": ("Negative Prompt", "text"),
    "seed": ("KSampler", "seed"),
    "instantid_weight": ("InstantID Apply", "weight"),
    "facedetailer_denoise": ("FaceDetailer", "denoise"),
}
def file_checksum(path: Path) -> str:
    if not path.exists():
        return f"MISSING:{path}"
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compute_config_hash(config: dict) -> str:
    hasher = hashlib.sha256()
    hasher.update(json.dumps(config, sort_keys=True).encode())
    for ref_map in (config.get("face_refs") or {}, config.get("loras") or {}):
        for rel_path in ref_map.values():
            hasher.update(file_checksum(REPO_ROOT / rel_path).encode())
    if config.get("pose_ref"):
        hasher.update(file_checksum(REPO_ROOT / config["pose_ref"]).encode())
    return hasher.hexdigest()


def load_manifest() -> dict:
    if MANIFEST_PATH.exists():
        return json.loads(MANIFEST_PATH.read_text())
    return {}


def save_manifest(manifest: dict) -> None:
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, sort_keys=True))


def needs_generation(image_id: str, config: dict, manifest: dict) -> bool:
    entry = manifest.get(image_id)
    if entry is None:
        return True
    current_hash = compute_config_hash(config)
    output_path = REPO_ROOT / entry.get("output", "")
    unchanged = entry.get("hash") == current_hash and output_path.exists()
    if config.get("status") == "approved":
        if not unchanged:
            print(f"  [warn] {image_id} is marked approved but its config/refs changed since "
                  f"the approved render — not auto-regenerating. Set status: needs_rework to redo it.")
        return False
    if config.get("status") == "needs_rework":
        return True
    return not unchanged


def set_node_input(workflow: dict, title: str, input_name: str, value) -> None:
    for node in workflow.values():
        if node.get("_meta", {}).get("title") == title:
            node["inputs"][input_name] = value
            return
    raise KeyError(f"no node titled {title!r} found in workflow")


def disable_node(workflow: dict, title: str) -> None:
    """Bypass a node: rewire its consumers to the node's own image input, then drop it."""
    for node_id, node in list(workflow.items()):
        if node.get("_meta", {}).get("title") == title:
            passthrough = node["inputs"].get("input_image") or node["inputs"].get("image")
            for other in workflow.values():
                for name, value in other["inputs"].items():
                    if isinstance(value, list) and value[0] == node_id:
                        other["inputs"][name] = passthrough
            del workflow[node_id]
            return


def build_workflow(config: dict, template: dict) -> dict:
    workflow = copy.deepcopy(template)
    for field, (title, input_name) in NODE_FIELD_MAP.items():
        if field in config and config[field] is not None:
            set_node_input(workflow, title, input_name, config[field])
    width, height = config.get("resolution", [None, None])
    if width:
        set_node_input(workflow, "Empty Latent Image", "width", width)
    if height:
        set_node_input(workflow, "Empty Latent Image", "height", height)
    if config.get("mode") == "draft":
        set_node_input(workflow, "KSampler", "steps", 12)
        disable_node(workflow, "FaceDetailer")
        if not config.get("reactor_enabled", True):
            disable_node(workflow, "ReActorFaceSwap")
            disable_node(workflow, "ReActorFaceSwap Manikanta")
    elif not config.get("reactor_enabled", True):
        disable_node(workflow, "ReActorFaceSwap")
        disable_node(workflow, "ReActorFaceSwap Manikanta")
    return workflow


def generate_one(image_id: str, config: dict, client: ComfyUIClient, template: dict) -> str:
    workflow = build_workflow(config, template)
    prompt_id = client.queue_prompt(workflow)
    print(f"  queued as {prompt_id}, waiting...")
    history_entry = client.wait_for_completion(prompt_id)
    images = client.output_images(history_entry)
    if not images:
        raise RuntimeError(f"{image_id}: no output images returned")
    dest = OUTPUTS_DIR / f"{image_id}.png"
    client.download_image(images[0], dest)
    return str(dest.relative_to(REPO_ROOT))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--comfy-url", default="http://127.0.0.1:8188")
    parser.add_argument("--only", nargs="*", help="only process these image ids")
    args = parser.parse_args()

    if not WORKFLOW_FILE.exists():
        sys.exit(f"missing {WORKFLOW_FILE} — author/export it from a running ComfyUI session first (Phase 2)")
    template = json.loads(WORKFLOW_FILE.read_text())

    manifest = load_manifest()
    client = ComfyUIClient(args.comfy_url)

    config_paths = sorted(CONFIGS_DIR.glob("*.yaml"))
    for config_path in config_paths:
        config = yaml.safe_load(config_path.read_text())
        image_id = config["id"]
        if args.only and image_id not in args.only:
            continue
        if not needs_generation(image_id, config, manifest):
            print(f"[{image_id}] skipped (unchanged / approved)")
            continue

        print(f"[{image_id}] generating ({config.get('mode', 'final')} mode)...")
        try:
            output_rel_path = generate_one(image_id, config, client, template)
        except Exception as exc:
            print(f"[{image_id}] FAILED: {exc}", file=sys.stderr)
            continue

        manifest[image_id] = {
            "hash": compute_config_hash(config),
            "output": output_rel_path,
            "mode": config.get("mode", "final"),
        }
        save_manifest(manifest)
        print(f"[{image_id}] done -> {output_rel_path}")


if __name__ == "__main__":
    main()
