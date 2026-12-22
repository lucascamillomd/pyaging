import io
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock

import pytest
from rich.console import Console

from pyaging.logger._live import ClockRunDisplay, SimpleStep, display_enabled


@pytest.fixture
def hf_progress_settings():
    """Restore the public HF settings touched by the progress tests."""
    from huggingface_hub.utils import are_progress_bars_disabled, disable_progress_bars, enable_progress_bars

    was_disabled = are_progress_bars_disabled()
    enable_progress_bars()
    try:
        yield
    finally:
        (disable_progress_bars if was_disabled else enable_progress_bars)()


def _forced_console(buffer):
    return Console(file=buffer, force_terminal=True, width=100, color_system=None)


def test_display_enabled_tracks_verbose():
    assert display_enabled(True) is True
    assert display_enabled(False) is False
    assert display_enabled(0) is False


def test_clock_run_display_full_lifecycle_collapses_to_summary():
    buffer = io.StringIO()
    display = ClockRunDisplay(["horvath2013", "altumage"], "cpu", console=_forced_console(buffer))
    with display:
        display.start_clock("horvath2013")
        display.stage("horvath2013", "predicting")
        display.finish_clock("horvath2013")
        display.start_clock("altumage")
        display.warn("altumage", "research use only")
        display.finish_clock("altumage")
        display.finish(n_samples=32)
    output = buffer.getvalue()

    assert "predict_age" in output
    assert "horvath2013" in output
    assert "altumage" in output
    assert "32 samples" in output
    assert "research use only" in output


def test_clock_run_display_marks_running_clock_failed_on_exception():
    buffer = io.StringIO()
    display = ClockRunDisplay(["horvath2013"], "cpu", console=_forced_console(buffer))
    try:
        with display:
            display.start_clock("horvath2013")
            raise RuntimeError("boom")
    except RuntimeError:
        pass

    assert display.rows["horvath2013"]["status"] == "failed"
    assert "failed" in buffer.getvalue()


def test_simple_step_prints_summary_line():
    buffer = io.StringIO()
    step = SimpleStep("downloading data.pkl", console=_forced_console(buffer))
    with step:
        pass
    step.done("example data at pyaging_data/data.pkl")

    assert "example data at pyaging_data/data.pkl" in buffer.getvalue()


def test_disabled_display_renders_nothing():
    buffer = io.StringIO()
    console = _forced_console(buffer)
    display = ClockRunDisplay(["horvath2013"], "cpu", console=console, enabled=False)
    with display:
        display.start_clock("horvath2013")
        display.finish_clock("horvath2013")
        display.finish(n_samples=5)
    step = SimpleStep("quiet work", console=console, enabled=False)
    with step:
        step.done("should not appear")

    assert display._summary is None
    assert step._final is None
    assert buffer.getvalue() == ""


def test_display_logger_routes_warnings_and_drops_info():
    from pyaging.logger._live import DisplayLogger

    captured = []
    shim = DisplayLogger(captured.append)
    shim.info("The preprocessing method is scale", indent_level=2)
    shim.start_progress("Check features started")
    shim.log_time()
    shim.warning("⚠️ 12% of features missing and imputed with defaults", indent_level=2)

    assert captured == ["12% of features missing and imputed with defaults"]


def test_pipeline_warnings_persist_in_the_summary():
    buffer = io.StringIO()
    display = ClockRunDisplay(["horvath2013"], "cpu", console=_forced_console(buffer))
    with display:
        display.start_clock("horvath2013")
        display.warn("horvath2013", "12% of features missing and imputed with defaults")
        display.finish_clock("horvath2013")
        display.finish(n_samples=32)

    assert "12% of features missing and imputed with defaults" in buffer.getvalue()


def test_running_clock_shows_batch_progress():
    buffer = io.StringIO()
    console = _forced_console(buffer)
    display = ClockRunDisplay(["horvath2013"], "cpu", console=console)
    display.start_clock("horvath2013", "predicting")
    display.progress("horvath2013", 3, 10)
    console.print(display)

    assert "3/10" in buffer.getvalue()


def test_plain_region_prints_intro_and_final_for_captured_output():
    buffer = io.StringIO()
    plain_console = Console(file=buffer, force_terminal=False, force_jupyter=False, width=100)
    step = SimpleStep("downloading data.pkl", console=plain_console)
    with step:
        step.done("example data at pyaging_data/data.pkl")
    output = buffer.getvalue()

    assert "downloading data.pkl" in output
    assert "example data at pyaging_data/data.pkl" in output


def test_simple_step_payload_renders_under_completion_line():
    buffer = io.StringIO()
    step = SimpleStep("loading metadata", console=_forced_console(buffer))
    with step:
        step.payload("horvath2013 · altumage · phenoage")
        step.done("3 clocks available")
    output = buffer.getvalue()

    assert "3 clocks available" in output
    assert "horvath2013 · altumage · phenoage" in output


def test_disabled_step_suppresses_payloads_too():
    buffer = io.StringIO()
    step = SimpleStep("loading metadata", console=_forced_console(buffer), enabled=False)
    with step:
        step.payload("should not appear")
        step.done("also hidden")

    assert buffer.getvalue() == ""


def test_quiet_hf_bars_preserves_other_library_progress_settings(hf_progress_settings):
    from huggingface_hub.utils import are_progress_bars_disabled, disable_progress_bars

    from pyaging.logger._live import quiet_hf_bars

    disable_progress_bars("other-library")
    with quiet_hf_bars(False):
        assert are_progress_bars_disabled("other-library")

    assert are_progress_bars_disabled("other-library")
    assert not are_progress_bars_disabled()


def test_quiet_hf_bars_does_not_silence_other_threads(hf_progress_settings):
    from huggingface_hub.utils import are_progress_bars_disabled

    from pyaging.logger._live import quiet_hf_bars

    with quiet_hf_bars(False), ThreadPoolExecutor(max_workers=1) as pool:
        assert pool.submit(are_progress_bars_disabled).result() is False


def test_silent_step_disables_its_hf_download_bar(monkeypatch, capsys):
    from huggingface_hub.utils import tqdm

    from pyaging.logger._live import live_step
    from pyaging.utils._hf import download_hf_file

    def download_with_progress(**kwargs):
        progress_class = kwargs.get("tqdm_class", tqdm)
        with progress_class(total=1, desc="hub download", disable=False) as bar:
            bar.update(1)
        return "cached.pt"

    monkeypatch.setattr("pyaging.utils._hf.hf_hub_download", download_with_progress)

    with live_step("loading data", False):
        assert download_hf_file("data.pt") == "cached.pt"

    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == ""


def _live_output(display, height, width=100):
    console = Console(file=io.StringIO(), width=width, height=height, color_system=None)
    console.print(display)
    return console.file.getvalue()


def _running_display(finished, total=40):
    names = [f"clock{index:02d}" for index in range(total)]
    display = ClockRunDisplay(names, "cpu", console=Console(file=io.StringIO()), enabled=False)
    for name in names[:finished]:
        display.start_clock(name)
        display.finish_clock(name)
    display.start_clock(names[finished], "predicting")
    display.warn(names[finished], "12% of features missing " * 20)
    return display, names


@pytest.mark.parametrize("finished", [0, 1, 20, 38, 39])
@pytest.mark.parametrize("height", [8, 24, 60])
def test_long_runs_keep_the_running_clock_on_screen(finished, height):
    display, names = _running_display(finished)
    output = _live_output(display, height)

    assert len(output.splitlines()) <= height - 1
    assert f"{names[finished]} predicting" in output
    shown = sum(name in output for name in names)
    earlier = re.search(r"(\d+) finished earlier", output)
    later = re.search(r"(\d+) more to run", output)
    hidden = sum(int(match.group(1)) for match in (earlier, later) if match)
    assert shown + hidden == len(names)


def test_short_runs_list_every_clock():
    display, names = _running_display(2, total=5)
    output = _live_output(display, 24)
    assert all(name in output for name in names)
    assert "more to run" not in output and "finished earlier" not in output


def test_narrow_terminals_crop_names_but_keep_the_spinner_and_counts():
    from pyaging.logger._live import SPARKLE_FRAMES

    display, names = _running_display(0, total=2)
    display.start_clock(names[1], "preprocessing the whole cohort at once")
    display.progress(names[1], 3, 12)
    row = next(line for line in _live_output(display, 24, width=50).splitlines() if "3/12" in line)
    assert row.strip()[0] in SPARKLE_FRAMES
    assert "…" in row


def test_prefetch_progress_is_shown_until_the_first_clock_starts():
    display = ClockRunDisplay(["a", "b"], "cpu", console=Console(file=io.StringIO()), enabled=False)
    display.fetching(1, 2)
    output = _live_output(display, 24)
    assert "downloading weights" in output and "1/2" in output
    display.start_clock("a")
    assert "downloading weights" not in _live_output(display, 24)


def test_an_interrupted_run_is_not_reported_as_a_failure_and_lists_finished_clocks():
    buffer = io.StringIO()
    display = ClockRunDisplay(["first", "second"], "cpu", console=_forced_console(buffer))
    with pytest.raises(KeyboardInterrupt), display:
        display.start_clock("first")
        display.warn("first", "research use only")
        display.finish_clock("first")
        display.start_clock("second")
        raise KeyboardInterrupt
    summary = buffer.getvalue().split("interrupted at second")[-1]

    assert "predict_age interrupted at second" in buffer.getvalue()
    assert "failed" not in summary
    assert "first" in summary and "research use only" in summary


def test_a_failed_run_lists_the_clocks_that_finished():
    buffer = io.StringIO()
    display = ClockRunDisplay(["first", "second"], "cpu", console=_forced_console(buffer))
    with pytest.raises(RuntimeError), display:
        display.start_clock("first")
        display.finish_clock("first")
        display.start_clock("second")
        raise RuntimeError("boom")
    summary = buffer.getvalue().split("failed at second")[-1]

    assert "boom" in summary
    assert "kept in adata.obs" in summary and "first" in summary


@pytest.mark.parametrize("encoding", ["cp1252", "ascii"])
def test_streams_that_cannot_encode_the_symbols_get_ascii_ones(encoding):
    raw = io.BytesIO()
    stream = io.TextIOWrapper(raw, encoding=encoding)
    console = Console(file=stream, width=100)
    with SimpleStep("aggregating…", console=console) as step:
        step.warn("Łódź has 2 × 3 values")
        step.done("16 samples · done")
    step.done("printed directly")
    display = ClockRunDisplay(["horvath2013"], "cpu", console=console)
    with display:
        display.start_clock("horvath2013")
        display.finish_clock("horvath2013")
        display.finish(n_samples=1)
    stream.flush()
    output = raw.getvalue().decode(encoding)

    assert "* 16 samples" in output
    assert "- ! " in output
    assert "* printed directly" in output
    assert "1 sample " in output


def test_display_colors_are_visible_on_light_and_dark_backgrounds():
    from pyaging.logger import _live

    def luminance(color):
        channels = [int(color[i : i + 2], 16) / 255 for i in (1, 3, 5)]
        linear = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
        return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]

    for name in ("TEAL", "SAND", "GREEN", "RED", "MUTED"):
        for background in ("#ffffff", "#1e1e1e"):
            low, high = sorted((luminance(getattr(_live, name)), luminance(background)))
            assert (high + 0.05) / (low + 0.05) >= 3, (name, background)


def test_notebook_updates_are_sent_only_when_the_frame_changes(monkeypatch):
    import IPython.display

    from pyaging.logger._live import _JupyterRegion

    handle = Mock()
    monkeypatch.setattr(IPython.display, "display", Mock(return_value=handle))
    region = _JupyterRegion(Console(file=io.StringIO(), force_jupyter=False), "still")
    frames = iter(["one", "one", "one", "two", "two"])
    drained = threading.Event()

    def next_frame(renderable):
        try:
            return next(frames)
        except StopIteration:
            drained.set()
            return "two"

    monkeypatch.setattr(region, "_html", next_frame)
    region.start()
    assert drained.wait(timeout=10)
    region.close()

    # One change while running, then the final update.
    assert [call.args[0].data for call in handle.update.call_args_list] == ["two", ""]
