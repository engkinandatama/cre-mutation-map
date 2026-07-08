"""
Configuration utilities using Hydra.
"""

import hydra
from omegaconf import DictConfig, OmegaConf
from pathlib import Path
from typing import Optional


def load_config(
    config_path: Optional[str] = None,
    overrides: Optional[list] = None
) -> DictConfig:
    """
    Load configuration file.

    Args:
        config_path: Path to config file (relative to config dir)
        overrides: List of Hydra overrides (e.g., ["dataset.subset=5000"])

    Returns:
        DictConfig object
    """
    if config_path is None:
        config_path = "default.yaml"

    # Initialize Hydra
    config_dir = Path(hydra.utils.get_original_cwd()) / "config"

    with hydra.initialize_config_dir(config_dir=str(config_dir), version_base=None):
        cfg = hydra.compose(
            config_name=config_path.replace(".yaml", ""),
            overrides=overrides or []
        )

    return cfg


def save_config(cfg: DictConfig, output_path: str):
    """Save config to YAML file."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w') as f:
        OmegaConf.save(config=cfg, f=f)


def print_config(cfg: DictConfig):
    """Pretty print configuration."""
    print(OmegaConf.to_yaml(cfg))


if __name__ == "__main__":
    # Example usage
    cfg = load_config()
    print_config(cfg)
