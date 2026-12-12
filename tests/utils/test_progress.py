from types import SimpleNamespace

import pytest

from pyaging.logger import Logger
from pyaging.utils._utils import progress


class RecordingLogger:
    def __init__(self):
        self.events = []

    def start_progress(self, message, indent_level):
        self.events.append(("start", indent_level))

    def finish_progress(self, message, indent_level):
        self.events.append(("finish", indent_level))


@progress("work")
def _work(value, logger, indent_level=2):
    return value + 1


def test_progress_accepts_keyword_arguments_and_uses_declared_default_indent():
    logger = RecordingLogger()

    assert _work(value=4, logger=logger) == 5
    assert logger.events == [("start", 2), ("finish", 2)]


def test_progress_accepts_positional_indent():
    logger = RecordingLogger()

    assert _work(4, logger, 3) == 5
    assert logger.events == [("start", 3), ("finish", 3)]


@progress("inner")
def _fail(logger):
    raise ValueError("failed work")


def test_failed_step_does_not_report_success_or_require_extra_logger_methods():
    logger = RecordingLogger()
    with pytest.raises(ValueError, match="failed work"):
        _fail(logger)

    assert logger.events == [("start", 1)]


def test_failed_step_preserves_outer_progress_timer(monkeypatch):
    logger = Logger("pyaging.test.failed-progress")
    monkeypatch.setattr(logger.logger, "disabled", True)
    times = iter([0.0, 10.0, 12.0])
    monkeypatch.setattr("pyaging.logger._logger.time", SimpleNamespace(time=times.__next__))

    logger.start_progress("outer")
    with pytest.raises(ValueError, match="failed work"):
        _fail(logger)
    logger.finish_progress("outer")

    assert logger.time_passed == 12.0
