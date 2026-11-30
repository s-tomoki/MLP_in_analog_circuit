"""Resolve project paths from config/paths.json."""

import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
_CFG = json.loads((PROJECT_ROOT / "config" / "paths.json").read_text(encoding="utf-8"))
REPO_ROOT = (PROJECT_ROOT / _CFG["repo_root"]).resolve()


def repo(key: str, **fmt) -> Path:
    """Path of a repo-relative entry of paths.json."""
    return REPO_ROOT / _CFG[key].format(**fmt)


def project(key: str) -> Path:
    """Path of a project-relative entry of paths.json."""
    return PROJECT_ROOT / _CFG[key]


def absolute(key: str) -> Path:
    return Path(_CFG[key])


def raw(key: str) -> str:
    return _CFG[key]
