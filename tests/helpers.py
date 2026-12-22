"""Small shared helpers; each call returns fresh, mutable state."""

import os
from pathlib import Path

import pytest
import torch

WEIGHTS_DIR = Path(__file__).resolve().parents[1] / "clocks" / "weights"


def missing_build_output(message):
    """Skip a test whose weights are not built, or fail it where a release requires them."""
    if os.environ.get("PYAGING_REQUIRE_WEIGHTS"):
        pytest.fail(message)
    pytest.skip(message)


def load_local_clock(name):
    """Load local build output on CPU; skip when it is absent."""
    path = WEIGHTS_DIR / f"{name}.pt"
    if not path.exists():
        missing_build_output(f"{path} is build output; generate it by running clocks/notebooks/{name}.ipynb")
    return torch.load(path, weights_only=False, map_location="cpu")


class RecordingLogger:
    """Record warnings while suppressing routine pipeline progress."""

    def __init__(self):
        self.warnings = []

    def warning(self, message, indent_level=2):
        self.warnings.append(message)

    def info(self, message, indent_level=2):
        pass

    error = start_progress = finish_progress = info
