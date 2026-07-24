"""Centralized configuration loading.

Every stage (W1..W8, dashboard) reads parameters through this module rather
than parsing YAML itself. This keeps the config file as the single source of
truth described in the README and makes it trivial to override individual
keys from the command line (`main.py --set key.path=value`) without touching
any stage's code.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG_PATH = Path("config/config.yaml")
DEFAULT_FEATURE_SETS_PATH = Path("config/feature_sets.yaml")


class ConfigError(RuntimeError):
    """Raised when the configuration file is missing or malformed."""


@dataclass
class PlatformConfig:
    """Thin, dict-backed configuration object with dotted-path access.

    Using a real class (rather than passing raw dicts between stages) gives
    every stage a single, typed entry point and lets us validate structure
    once at load time instead of re-deriving `.get(...)` chains everywhere.
    """

    data: dict[str, Any]
    feature_sets: dict[str, Any]
    source_path: Path

    def get(self, dotted_key: str, default: Any = None) -> Any:
        """Look up a dotted path, e.g. get('classical_models.test_size')."""
        node: Any = self.data
        for part in dotted_key.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def require(self, dotted_key: str) -> Any:
        sentinel = object()
        value = self.get(dotted_key, sentinel)
        if value is sentinel:
            raise ConfigError(f"Required config key missing: '{dotted_key}'")
        return value

    def feature_group_enabled(self, group_name: str) -> bool:
        return bool(self.feature_sets.get("groups", {}).get(group_name, False))

    def with_overrides(self, overrides: dict[str, Any]) -> "PlatformConfig":
        """Return a new config with dotted-path overrides applied.

        Used by `main.py --set stage.key=value` and by dashboard pages that
        need to display "what config produced this run" without mutating
        the on-disk file.
        """
        new_data = copy.deepcopy(self.data)
        for dotted_key, value in overrides.items():
            node = new_data
            parts = dotted_key.split(".")
            for part in parts[:-1]:
                node = node.setdefault(part, {})
            node[parts[-1]] = value
        return PlatformConfig(data=new_data, feature_sets=self.feature_sets, source_path=self.source_path)


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise ConfigError(f"Config file not found: {path}")
    with open(path, "r", encoding="utf-8") as fh:
        content = yaml.safe_load(fh)
    if content is None:
        raise ConfigError(f"Config file is empty: {path}")
    if not isinstance(content, dict):
        raise ConfigError(f"Config file must define a mapping at the top level: {path}")
    return content


def load_config(
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    feature_sets_path: str | Path = DEFAULT_FEATURE_SETS_PATH,
) -> PlatformConfig:
    """Load and validate the master config + feature-set toggle file."""
    config_path = Path(config_path)
    feature_sets_path = Path(feature_sets_path)

    data = _read_yaml(config_path)
    feature_sets = _read_yaml(feature_sets_path) if feature_sets_path.exists() else {"groups": {}}

    _validate_required_sections(data)
    return PlatformConfig(data=data, feature_sets=feature_sets, source_path=config_path)


def _validate_required_sections(data: dict[str, Any]) -> None:
    required_top_level = [
        "project", "dataset", "preprocessing", "features",
        "feature_selection", "classical_models", "deep_learning",
        "explainability", "evaluation", "reports",
    ]
    missing = [key for key in required_top_level if key not in data]
    if missing:
        raise ConfigError(
            f"config.yaml is missing required top-level section(s): {missing}"
        )
