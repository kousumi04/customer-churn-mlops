"""Smoke tests to verify core configuration and module imports."""

from pathlib import Path
import yaml


def test_config_files_exist_and_load() -> None:
    """Verify both YAML config files exist and parse cleanly."""
    for path_str in ["configs/config.yaml", "configs/model_config.yaml"]:
        path = Path(path_str)
        assert path.exists(), f"Missing config file: {path}"
        with path.open("r", encoding="utf-8") as file:
            data = yaml.safe_load(file)
        assert isinstance(data, dict) and len(data) > 0
