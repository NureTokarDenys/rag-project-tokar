"""Loads config/settings.toml. Paths in the config are relative to the project root."""
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "config" / "settings.toml"


def load(path: Path = CONFIG_PATH) -> dict:
    with open(path, "rb") as f:
        return tomllib.load(f)


def project_path(relative: str) -> Path:
    """'data/index/chroma' -> absolute path inside the project."""
    return ROOT / relative
