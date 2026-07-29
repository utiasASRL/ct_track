"""Shared data-path configuration for scripts (see config.yaml)."""
from pathlib import Path

import yaml

DEFAULT_CONFIG_PATH = Path(__file__).parent / "config.yaml"
REQUIRED_KEYS = ("detections_csv", "sensor_poses", "output_dir")


def load_script_config(path=None):
    """Load a script config; returns a dict with the paths expanded to Path objects."""
    path = DEFAULT_CONFIG_PATH if path is None else Path(path)
    with open(path) as f:
        config = yaml.safe_load(f)
    missing = [key for key in REQUIRED_KEYS if key not in config]
    if missing:
        raise KeyError(f"{path} is missing required keys: {missing}")
    for key in REQUIRED_KEYS:
        config[key] = Path(config[key]).expanduser()
    if "max_threads" in config:
        config["max_threads"] = int(config["max_threads"])
    config["merge_tracks"] = bool(config.get("merge_tracks", False))
    return config
