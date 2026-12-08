"""Portable project paths and YAML configuration loader."""
from pathlib import Path
from typing import Any
import yaml

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
CONFIGS_DIR: Path = PROJECT_ROOT / "configs"
RESULTS_DIR: Path = PROJECT_ROOT / "results"
RESEARCH_DIR: Path = PROJECT_ROOT / "research"


def load_config(config_path: Path | None = None) -> dict[str, Any]:
    """Load YAML configuration from configs/default.yaml by default."""
    path = config_path or (CONFIGS_DIR / "default.yaml")
    return yaml.safe_load(path.read_text(encoding="utf-8"))
