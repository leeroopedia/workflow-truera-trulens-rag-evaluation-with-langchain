"""Configuration loading and validation utilities."""

import logging
from pathlib import Path
from typing import Any, Dict

import yaml

logger = logging.getLogger(__name__)


def load_config(config_path: str) -> Dict[str, Any]:
    """Load and validate a YAML configuration file.

    Args:
        config_path: Path to the YAML configuration file.

    Returns:
        Dictionary of configuration values.

    Raises:
        FileNotFoundError: If the configuration file does not exist.
        yaml.YAMLError: If the file contains invalid YAML.
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    logger.info("Loading configuration from %s", config_path)
    with open(path) as f:
        config = yaml.safe_load(f)

    if config is None:
        raise ValueError(f"Configuration file is empty: {config_path}")

    _validate_config(config)
    return config


def _validate_config(config: Dict[str, Any]) -> None:
    """Validate required configuration sections exist.

    Args:
        config: Configuration dictionary to validate.

    Raises:
        ValueError: If required sections are missing.
    """
    required_sections = ["provider", "feedback", "app"]
    missing = [s for s in required_sections if s not in config]
    if missing:
        raise ValueError(
            f"Configuration missing required sections: {', '.join(missing)}"
        )

    if "type" not in config.get("provider", {}):
        raise ValueError("provider.type is required in configuration")

    logger.debug("Configuration validated successfully")
