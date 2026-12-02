"""Pinned model revisions (configs/models.json): loaders call from_pretrained(repo, revision=rev(repo)), so every
machine loads exactly the checkpoint the tool was validated with. Unpinned repos keep the cached / hub default."""
import json
from pathlib import Path

PINS = json.loads((Path(__file__).resolve().parents[1] / "configs" / "models.json").read_text())


def rev(repo):
    return PINS.get(repo)


def version(repo):
    """repo@<12-char sha> of what is loaded: the pin if there is one, else the hub's current main (needs network)."""
    if rev(repo):
        return f"{repo}@{rev(repo)[:12]}"
    from huggingface_hub import HfApi
    return f"{repo}@{HfApi().model_info(repo).sha[:12]}"
