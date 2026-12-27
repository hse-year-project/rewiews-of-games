from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

import pandas as pd


class Forecaster(Protocol):
    """A loaded model version (src.models.registry.Version, or a fake in tests)."""

    meta: dict[str, Any]

    @property
    def appids(self) -> set[int]: ...

    @property
    def types(self) -> set[str]: ...

    def forecast(self, appid: int, types: list[str] | None = None) -> pd.DataFrame: ...


Loader = Callable[[Path], Forecaster]
