"""Biological aging clocks and their preprocessing tools."""

from importlib import import_module as _import_module
from typing import TYPE_CHECKING

__version__ = "0.6.4"

__all__ = ["data", "logger", "models", "pp", "pred", "predict", "preprocess", "utils"]
_ALIASES = {"pp": "preprocess", "pred": "predict"}

if TYPE_CHECKING:
    from . import data, logger, models, predict, preprocess, utils
    from . import predict as pred
    from . import preprocess as pp


def __getattr__(name: str):
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = _import_module(f".{_ALIASES.get(name, name)}", __name__)
    globals()[name] = module
    return module


def __dir__():
    return sorted(set(globals()) | set(__all__))
