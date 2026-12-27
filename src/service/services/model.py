from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

import pandas as pd

from src.models.registry import list_versions, load_version


class Forecaster(Protocol):
    """A loaded model version (src.models.registry.Version, or a fake in tests)."""

    meta: dict[str, Any]

    @property
    def appids(self) -> set[int]: ...

    @property
    def types(self) -> set[str]: ...

    def forecast(self, appid: int, types: list[str] | None = None) -> pd.DataFrame: ...


Loader = Callable[[Path], Forecaster]


def load_model(
    model_dir: Path, version: str | None, loader: Loader = load_version
) -> Forecaster | None:
    """The named version, or the newest; None if there is no version."""
    if version:
        path = model_dir / version
        if not (path / "meta.json").exists():
            raise FileNotFoundError(f"model version {version} not found in {model_dir}")
        return loader(path)
    versions = list_versions(model_dir)
    return loader(versions[-1]) if versions else None
