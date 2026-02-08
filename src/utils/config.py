"""Configuration loading from YAML files."""

import logging
from pathlib import Path
from typing import Any, Dict

import yaml

logger = logging.getLogger(__name__)

DEFAULT_CONFIG = {
    "model": {
        "model_id": "princeton-nlp/gemma-2-9b-it-SimPO",
        "torch_dtype": "bfloat16",
        "device": "cuda",
    },
    "generation": {
        "do_sample": False,
        "max_new_tokens": 200,
        "temperature": 1.0,
        "top_p": 1.0,
    },
}


def load_config(config_path: str | None = None) -> Dict[str, Any]:
    """Load inference configuration from a YAML file.

    Falls back to defaults for any missing keys.

    Args:
        config_path: Path to a YAML config file. If None, returns defaults.

    Returns:
        Configuration dictionary with 'model' and 'generation' sections.
    """
    config = _deep_copy_dict(DEFAULT_CONFIG)

    if config_path is not None:
        path = Path(config_path)
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")

        logger.info("Loading config from %s", config_path)
        with open(path, "r") as f:
            user_config = yaml.safe_load(f) or {}

        # Merge user config over defaults
        for section in ("model", "generation"):
            if section in user_config:
                config[section].update(user_config[section])

    return config


def _deep_copy_dict(d: Dict[str, Any]) -> Dict[str, Any]:
    """Create a shallow copy of a nested dict (one level deep)."""
    return {k: dict(v) if isinstance(v, dict) else v for k, v in d.items()}
