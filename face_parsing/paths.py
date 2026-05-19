from __future__ import annotations

from pathlib import Path


def project_root() -> Path:
    """Return repository root (directory containing `assets/`, `weights/`, etc.)."""
    # face_parsing/paths.py -> face_parsing/ -> repo root
    return Path(__file__).resolve().parents[1]


def default_weights_dir() -> Path:
    return project_root() / "weights"


def default_assets_dir() -> Path:
    return project_root() / "assets"


def default_assets_images_dir() -> Path:
    return default_assets_dir() / "images"


def default_assets_results_dir() -> Path:
    return default_assets_dir() / "results"

