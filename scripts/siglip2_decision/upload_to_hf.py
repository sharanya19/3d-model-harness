"""Upload F:\\models\\somi-adversarial-review-decision to public Hugging Face repo using HF_TOKEN env var."""
from __future__ import annotations

import os
from pathlib import Path
from huggingface_hub import HfApi

MODEL_DIR = Path(r"F:\models\somi-adversarial-review-decision")
REPO_NAME = "somi-adversarial-review-decision"


def main() -> None:
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("Set HF_TOKEN in your environment (or run `hf auth login`) before uploading.")
    api = HfApi(token=token)
    user = api.whoami()["name"]
    repo_id = f"{user}/{REPO_NAME}"
    api.create_repo(repo_id=repo_id, repo_type="model", private=False, exist_ok=True)
    api.upload_folder(
        folder_path=str(MODEL_DIR),
        repo_id=repo_id,
        repo_type="model",
        commit_message="Upload somi-adversarial-review-decision (d1-omni-600M v2 Real+Synth 76.25% + SigLIP2 v4a 82.5% + Gemma4-Vision tok=70)",
    )
    print(f"Uploaded publicly to https://huggingface.co/{repo_id}")


if __name__ == "__main__":
    main()
