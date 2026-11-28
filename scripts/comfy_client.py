"""Thin client for ComfyUI's HTTP API (queue a prompt, wait for it, fetch outputs)."""
import time
import urllib.parse
import uuid
from pathlib import Path

import requests


class ComfyUIClient:
    def __init__(self, base_url: str, poll_interval: float = 2.0, timeout: float = 1800.0):
        self.base_url = base_url.rstrip("/")
        self.client_id = str(uuid.uuid4())
        self.poll_interval = poll_interval
        self.timeout = timeout

    def queue_prompt(self, workflow: dict) -> str:
        resp = requests.post(
            f"{self.base_url}/prompt",
            json={"prompt": workflow, "client_id": self.client_id},
            timeout=30,
        )
        resp.raise_for_status()
        data = resp.json()
        if data.get("node_errors"):
            raise RuntimeError(f"ComfyUI rejected workflow: {data['node_errors']}")
        return data["prompt_id"]

    def wait_for_completion(self, prompt_id: str) -> dict:
        deadline = time.monotonic() + self.timeout
        while time.monotonic() < deadline:
            resp = requests.get(f"{self.base_url}/history/{prompt_id}", timeout=30)
            resp.raise_for_status()
            history = resp.json()
            if prompt_id in history:
                return history[prompt_id]
            time.sleep(self.poll_interval)
        raise TimeoutError(f"prompt {prompt_id} did not complete within {self.timeout}s")

    @staticmethod
    def output_images(history_entry: dict) -> list[dict]:
        images = []
        for node_output in history_entry.get("outputs", {}).values():
            for image in node_output.get("images", []):
                images.append(image)
        return images

    def download_image(self, image: dict, dest_path: Path) -> None:
        params = {
            "filename": image["filename"],
            "subfolder": image.get("subfolder", ""),
            "type": image.get("type", "output"),
        }
        url = f"{self.base_url}/view?{urllib.parse.urlencode(params)}"
        resp = requests.get(url, timeout=60)
        resp.raise_for_status()
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        dest_path.write_bytes(resp.content)
