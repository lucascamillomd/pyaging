"""Rich-based live progress display for interactive terminals and notebooks.

pyaging's step display is the package's only output channel. At
``verbose=True`` interactive runs (Jupyter or a TTY) get the animated
version: pending steps as hollow circles, the active step as a spinner with
its current stage and progress bars, finished steps as check marks with
timings, and a summary once the run completes. Non-interactive output
(pipes, CI) skips the animation and prints only the final summary lines.
Pipeline warnings (missing features, research-only clocks, ...) surface on
the display and persist in the summary. ``verbose=False`` is fully silent.

In notebooks the animation is pushed through an IPython display handle that
updates one regular output in place - not an ipywidgets container, whose
background is frontend-controlled (white in VS Code dark mode) and which
leaves an empty output slot behind. The summary replaces the animation in the
same output, so a finished cell holds exactly one themed block. Terminals use
rich's native Live with a transient region and a printed summary.

A long run shows a window around the running clock while it is live, and every
clock in the summary. Output streams that cannot encode the symbols (Windows
code pages, for instance) get ASCII ones.
"""

import contextlib
import sys
import threading
import time
from contextvars import ContextVar

from rich.console import Console, Group

try:
    # Private rich helper; guarded so a future rich release degrades notebooks
    # to the non-animated region (final summary lines only) instead of
    # breaking `import pyaging`.
    from rich.jupyter import _render_segments
except ImportError:  # pragma: no cover
    _render_segments = None
from rich.live import Live
from rich.progress_bar import ProgressBar
from rich.table import Table
from rich.text import Text

# Mid-tones with at least 3:1 contrast on white and on dark notebook or
# terminal backgrounds, since the display cannot tell which one it is on.
TEAL = "#178fa0"
SAND = "#b8860b"
GREEN = "#23995a"
RED = "#e5484d"
MUTED = "#7a8290"
TRACK = "#3a4351"

# Claude Code's spinner: ping-pong sparkle frames at 120 ms per frame, and
# the black-circle glyph for completed items with an elbow for sub-lines.
_SPARKLE_BASE = ["·", "✢", "✳", "✶", "✻", "✽"] if sys.platform == "darwin" else ["·", "✢", "*", "✶", "✻", "✽"]
SPARKLE_FRAMES = _SPARKLE_BASE + _SPARKLE_BASE[::-1]
DOT = "⏺" if sys.platform == "darwin" else "●"
ELBOW = "⎿"
_ASCII = {DOT: "*", ELBOW: "-", "○": "-", "·": "-", "…": "...", "⚠": "!", "×": "x"}

# Lines a notebook animation may use; terminals use their own height.
_NOTEBOOK_LINES = 24

_console = Console()
_hf_bars_disabled = ContextVar("pyaging_hf_bars_disabled", default=False)


class Sparkle:
    """Claude-Code-style sparkle spinner: time-based ping-pong frames."""

    def __init__(self, style: str = SAND):
        self.style = style

    def __rich_console__(self, console, options):
        frame = int(time.perf_counter() * 1000 / 120) % len(SPARKLE_FRAMES)
        yield Text(SPARKLE_FRAMES[frame], style=self.style)

    def __rich_measure__(self, console, options):
        from rich.measure import Measurement

        return Measurement(1, 1)


class Shimmer:
    """Status text with a highlight sweeping across it, one char per 200 ms.

    The glimmer position runs right-to-left over the text width plus a
    20-column overshoot, so the highlight periodically leaves the text and
    the message rests between sweeps - same cycle Claude Code uses.
    """

    def __init__(self, message: str, base: str | None = TEAL, glow: str = "bold"):
        self.message = message
        self.base = base
        self.glow = glow

    def __rich_console__(self, console, options):
        width = len(self.message)
        cycle = width + 20
        position = width + 10 - (int(time.perf_counter() * 1000 / 200) % cycle)
        text = Text()
        for index, char in enumerate(self.message):
            base = self.base if self.base else None
            text.append(char, style=self.glow if abs(index - position) <= 1 else base)
        yield _cropped(text)

    def __rich_measure__(self, console, options):
        from rich.measure import Measurement

        width = len(self.message)
        return Measurement(width, width)


def _encodes(console: Console, text: str) -> bool:
    """Whether the console's stream can represent ``text``."""
    try:
        text.encode(console.encoding)
    except (UnicodeEncodeError, LookupError):
        return False
    return True


def _print(console: Console, renderable):
    """Print, replacing characters that the output stream cannot encode.

    Redirected output on Windows uses a legacy code page, where writing a
    status symbol would otherwise raise and abort the pipeline.
    """
    with console.capture() as captured:
        console.print(renderable)
    text = captured.get()
    if _encodes(console, text):
        console.print(renderable)
        return
    console.file.write("".join(c if _encodes(console, c) else _ASCII.get(c, "?") for c in text))
    console.file.flush()


def display_enabled(verbose) -> bool:
    """Whether the display should render at all (False means fully silent)."""
    return bool(verbose)


@contextlib.contextmanager
def quiet_hf_bars(verbose=True):
    """Suppress bars for this run without changing global Hub settings.

    Non-interactive verbose runs keep the bars: they are the only live
    progress signal there. Nested quiet contexts remain quiet.
    """
    animated = _console.is_jupyter or _console.is_interactive
    token = _hf_bars_disabled.set(_hf_bars_disabled.get() or not verbose or animated)
    try:
        yield
    finally:
        _hf_bars_disabled.reset(token)


def _bar(completed: float, total: float | None, width: int = 24, pulse: bool = False):
    return ProgressBar(
        total=total,
        completed=completed,
        width=width,
        pulse=pulse,
        style=TRACK,
        complete_style=TEAL,
        finished_style=TEAL,
        pulse_style=TEAL,
    )


@contextlib.contextmanager
def live_step(label: str, verbose):
    """Yield (step, pipeline_logger) for one pipeline entry point.

    The step renders animated when interactive, prints final lines when
    piped, and is fully silent at verbose=False - callers keep one code path.
    """
    with quiet_hf_bars(verbose), SimpleStep(label, enabled=display_enabled(verbose)) as step:
        yield step, DisplayLogger(step.warn)


class DisplayLogger:
    """Duck-typed stand-in for pyaging's Logger that feeds a live display.

    While the live display is active the pipeline functions log through this
    shim: warnings and errors surface on the display, info-level messages are
    dropped (the display already narrates the stages).
    """

    def __init__(self, warn_sink):
        self._warn = warn_sink

    def _record(self, message):
        self._warn(str(message).replace("⚠️", "").strip())

    def warning(self, message, *args, **kwargs):
        self._record(message)

    def error(self, message, *args, **kwargs):
        self._record(message)

    def __getattr__(self, name):
        # Every other Logger method (info, start_progress, log_time, ...) is a no-op
        def _noop(*args, **kwargs):
            return None

        return _noop


class _JupyterRegion:
    """Animates a renderable by updating one IPython display handle in place."""

    def __init__(self, console: Console, renderable):
        self.console = console
        self.renderable = renderable
        self._handle = None
        self._frame = None
        self._stop = threading.Event()
        self._thread = None

    def _html(self, renderable):
        segments = list(self.console.render(renderable, self.console.options))
        return _render_segments(segments)

    def start(self):
        from IPython.display import HTML, display

        self._frame = self._html(self.renderable)
        self._handle = display(HTML(self._frame), display_id=True)
        self._thread = threading.Thread(target=self._refresh_loop, daemon=True)
        self._thread.start()

    def _refresh_loop(self):
        from IPython.display import HTML

        while not self._stop.wait(0.08):
            # a failed frame must never kill the run
            with contextlib.suppress(Exception):
                frame = self._html(self.renderable)
                # Every update travels to the browser, so send changes only.
                if frame != self._frame:
                    self._handle.update(HTML(frame))
                    self._frame = frame

    def close(self, final=None):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1)
        if self._handle is not None:
            from IPython.display import HTML

            with contextlib.suppress(Exception):
                self._handle.update(HTML(self._html(final) if final is not None else ""))


class _TerminalRegion:
    """Animates a renderable with rich Live; the summary is printed after."""

    def __init__(self, console: Console, renderable):
        self.console = console
        self._live = Live(renderable, console=console, refresh_per_second=12, transient=True)

    def start(self):
        self._live.start()

    def close(self, final=None):
        self._live.stop()
        if final is not None:
            _print(self.console, final)


class _PlainRegion:
    """Non-interactive output (pipes, CI): an intro line, then final lines."""

    def __init__(self, console: Console, renderable):
        self.console = console
        self.renderable = renderable

    def start(self):
        intro = getattr(self.renderable, "plain_intro", None)
        if intro is not None:
            _print(self.console, intro())

    def close(self, final=None):
        if final is not None:
            _print(self.console, final)


class _NullRegion:
    """verbose=False: nothing is ever rendered."""

    def __init__(self, console: Console, renderable):
        pass

    def start(self):
        pass

    def close(self, final=None):
        pass


def _make_region(console: Console, renderable, enabled: bool = True):
    if not enabled:
        return _NullRegion(console, renderable)
    if console.is_jupyter and _render_segments is not None:
        return _JupyterRegion(console, renderable)
    if console.is_interactive and _encodes(console, "".join(SPARKLE_FRAMES) + "".join(_ASCII)):
        return _TerminalRegion(console, renderable)
    return _PlainRegion(console, renderable)


def _failure_text(exc_type, exc, label: str):
    """Headline and detail for a run that ended in an exception."""
    if issubclass(exc_type, KeyboardInterrupt):
        return Text.assemble((f"{DOT} ", f"bold {SAND}"), (f"{label} interrupted", SAND)), ""
    exc_text = str(exc).strip() if exc is not None else ""
    return Text.assemble((f"{DOT} ", f"bold {RED}"), (f"{label} failed", RED)), exc_text


def _cropped(text: Text) -> Text:
    """Keep ``text`` on one line, ending in an ellipsis where space runs out."""
    text.no_wrap = True
    text.overflow = "ellipsis"
    return text


def _live_grid(*cells):
    """One animated line. Cropped text gives way first; spinners, bars and counts keep their width."""
    grid = Table.grid(padding=(0, 1))
    for cell in cells:
        flexible = isinstance(cell, Shimmer) or (isinstance(cell, Text) and cell.no_wrap)
        grid.add_column(no_wrap=not flexible)
    grid.add_row(*cells)
    return grid


class ClockRunDisplay:
    """Live step tree for a predict_age run: one row per clock."""

    def __init__(self, clock_names, device: str, console: Console | None = None, enabled: bool = True):
        self.console = console or _console
        self.device = device
        self.enabled = enabled
        self.order = list(clock_names)
        self.rows = {
            name: {"status": "pending", "stage": "", "seconds": None, "t0": None, "progress": None, "warnings": []}
            for name in self.order
        }
        self.started = time.perf_counter()
        self._fetching = None
        self._summary = None
        self._spinner = Sparkle()
        self._region = _make_region(self.console, self, enabled=enabled)

    def plain_intro(self):
        return Text.assemble(
            (f"{DOT} ", TEAL),
            ("predict_age", "bold"),
            (f" · {len(self.order)} clock{'s' if len(self.order) != 1 else ''} · {self.device} · running…", MUTED),
        )

    # -- lifecycle ----------------------------------------------------------
    def __enter__(self):
        self._region.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is not None:
            stopped = [n for n in self.order if self.rows[n]["status"] == "running"]
            headline, exc_text = _failure_text(exc_type, exc, "predict_age")
            if stopped:
                headline.append(f" at {stopped[0]}", style=headline.spans[-1].style)
            lines = [headline]
            for name in stopped:
                self.rows[name]["status"] = "failed"
                for message in self.rows[name]["warnings"]:
                    if message.strip() != exc_text:
                        lines.append(Text.assemble((f"  {ELBOW} ", MUTED), (message, MUTED)))
            if exc_text:
                lines.append(Text.assemble((f"  {ELBOW} ", MUTED), (exc_text, RED)))
            finished = self._finished_lines()
            if finished:
                lines.append(Text("  finished clocks are kept in adata.obs", style=MUTED))
            final = Group(*lines, *finished)
        else:
            final = self._summary
        self._region.close(final)
        return False

    def fetching(self, completed: int, total: int):
        """Show the shared download that runs before the first clock starts."""
        self._fetching = (completed, total)

    def start_clock(self, name: str, stage: str = "loading weights"):
        self._fetching = None
        row = self.rows[name]
        row["status"] = "running"
        row["stage"] = stage
        row["t0"] = time.perf_counter()

    def stage(self, name: str, stage: str):
        row = self.rows[name]
        row["stage"] = stage
        row["progress"] = None

    def progress(self, name: str, completed: int, total: int):
        self.rows[name]["progress"] = (completed, total)

    def warn(self, name: str, message: str):
        if message:
            self.rows[name]["warnings"].append(message)

    def finish_clock(self, name: str):
        row = self.rows[name]
        row["status"] = "done"
        row["seconds"] = time.perf_counter() - row["t0"] if row["t0"] else None
        row["stage"] = ""
        row["progress"] = None

    def _finished_lines(self):
        """One line per finished clock, each followed by its warnings."""
        lines = []
        for name in self.order:
            row = self.rows[name]
            if row["status"] != "done":
                continue
            seconds = f" ({row['seconds']:.1f}s)" if row["seconds"] is not None else ""
            lines.append(Text.assemble((f"  {DOT} ", GREEN), (name, "bold"), (seconds, MUTED)))
            for message in row["warnings"]:
                lines.append(Text.assemble((f"    {ELBOW} ", MUTED), ("⚠ ", SAND), (message, MUTED)))
        return lines

    def finish(self, n_samples: int):
        """Compose the summary that replaces the animation on completion."""
        if not self.enabled:
            return
        elapsed = time.perf_counter() - self.started
        done = [n for n in self.order if self.rows[n]["status"] == "done"]
        lines = [
            Text.assemble(
                (f"{DOT} ", GREEN),
                ("predict_age", "bold"),
                (
                    f" · {len(done)} clock{'s' if len(done) != 1 else ''}"
                    f" · {n_samples} sample{'s' if n_samples != 1 else ''} · {elapsed:.1f}s · {self.device}",
                    MUTED,
                ),
                (" · results in adata.obs", MUTED),
            )
        ]
        self._summary = Group(*lines, *self._finished_lines())

    # -- rendering ----------------------------------------------------------
    def _live_line(self, name: str):
        """A clock's own line while the run is live; its warnings are counted, not quoted."""
        row = self.rows[name]
        if row["status"] == "pending":
            return Text.assemble(("  ○ ", MUTED), (name, MUTED))
        if row["status"] == "running":
            cells = [Text(" "), self._spinner, _cropped(Text(name, style="bold")), Shimmer(row["stage"])]
            progress = row["progress"]
            if progress and progress[1] > 1:
                completed, total = progress
                cells.append(_bar(completed, total, width=16))
                cells.append(Text(f"{completed}/{total}", style=MUTED))
            return _live_grid(*cells)
        if row["status"] == "failed":
            return Text.assemble((f"  {DOT} ", f"bold {RED}"), (name, "bold"), (" stopped", RED))
        seconds = f" ({row['seconds']:.1f}s)" if row["seconds"] is not None else ""
        line = Text.assemble((f"  {DOT} ", GREEN), (name, "bold"), (seconds, MUTED))
        if row["warnings"]:
            line.append(f"  ⚠ {len(row['warnings'])}", style=SAND)
        return line

    def _live_rows(self, room: int):
        """The clock lines that fit in ``room``, always including the running clock."""
        done, running, pending = [], [], []
        for name in self.order:
            status = self.rows[name]["status"]
            (done if status == "done" else pending if status == "pending" else running).append(name)
        active = []
        for name in running:
            active.append(self._live_line(name))
            for message in self.rows[name]["warnings"]:
                one_line = " ".join(message.split())
                active.append(Text.assemble((f"    {ELBOW} ", MUTED), ("⚠ ", SAND), (one_line, MUTED)))
        active = active[: max(room, 1)]

        room -= len(active)
        if len(done) + len(pending) > room:
            # Collapsed groups need a line each. Show what comes next, then as
            # many of the latest results as fit.
            room = max(room - (len(done) > 0) - (len(pending) > 0), 0)
            shown_pending = min(len(pending), max(room - len(done), min(3, room)))
            shown_done = min(len(done), room - shown_pending)
        else:
            shown_pending, shown_done = len(pending), len(done)

        hidden = len(done) - shown_done
        if hidden:
            yield Text.assemble((f"  {DOT} ", GREEN), (f"{hidden} finished earlier", MUTED))
        for name in done[hidden:]:
            yield self._live_line(name)
        yield from active
        for name in pending[:shown_pending]:
            yield self._live_line(name)
        if len(pending) > shown_pending:
            yield Text(f"  ○ {len(pending) - shown_pending} more to run", style=MUTED)

    def __rich_console__(self, console, options):
        done_count = sum(1 for n in self.order if self.rows[n]["status"] == "done")
        elapsed = time.perf_counter() - self.started
        yield _live_grid(
            self._spinner,
            _cropped(Text.assemble(("predict_age", "bold"), (f" · {self.device}", MUTED))),
            _bar(done_count, len(self.order), width=18),
            Text(f"{done_count}/{len(self.order)} clocks · {elapsed:.0f}s", style=MUTED),
        )
        # The header takes one line, and the cursor rests on another.
        lines = _NOTEBOOK_LINES if console.is_jupyter else console.height
        fetching = self._fetching
        if fetching is not None:
            lines -= 1
            completed, total = fetching
            yield _live_grid(
                Text(" "),
                self._spinner,
                Shimmer("downloading weights"),
                _bar(completed, total, width=16),
                Text(f"{completed}/{total}", style=MUTED),
            )
        for line in self._live_rows(lines - 2):
            yield _cropped(line) if isinstance(line, Text) else line


class SimpleStep:
    """Animated pulse bar while working; a summary line replaces it after.

    ``update(label)`` changes the stage text mid-run. ``done(message)`` inside
    the ``with`` block sets the completion line. ``warn(message)`` keeps a
    pipeline warning visible under the final line. Used without entering the
    context (e.g. cache hits), ``done`` prints directly.
    """

    def __init__(self, label: str, console: Console | None = None, enabled: bool = True):
        self.console = console or _console
        self.label = label
        self.enabled = enabled
        self.warnings = []
        self.payloads = []
        self.started = time.perf_counter()
        self._spinner = Sparkle()
        self._region = None
        self._final = None

    def __enter__(self):
        self._region = _make_region(self.console, self, enabled=self.enabled)
        self._region.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is not None:
            headline, exc_text = _failure_text(exc_type, exc, self.label)
            lines = [headline]
            for message in self.warnings:
                if message.strip() != exc_text:
                    lines.append(Text.assemble((f"  {ELBOW} ", MUTED), (message, MUTED)))
            if exc_text:
                lines.append(Text.assemble((f"  {ELBOW} ", MUTED), (exc_text, RED)))
            final = Group(*lines)
        else:
            final = self._final
        self._region.close(final)
        self._region = None
        return False

    def update(self, label: str):
        self.label = label

    def warn(self, message: str):
        if message:
            self.warnings.append(str(message).strip())

    def payload(self, renderable):
        """Attach a result block rendered under the completion line."""
        self.payloads.append(renderable)

    def plain_intro(self):
        return Text.assemble((f"{DOT} ", TEAL), (self.label, "bold"), (" …", MUTED))

    def done(self, message: str):
        if not self.enabled:
            return
        text = Text.assemble((f"{DOT} ", GREEN), (message, ""))
        if self.warnings or self.payloads:
            elbows = [Text.assemble((f"  {ELBOW} ", MUTED), ("⚠ ", SAND), (m, MUTED)) for m in self.warnings]
            text = Group(text, *elbows, *self.payloads)
        if self._region is not None:
            self._final = text
        else:
            _print(self.console, text)

    def __rich_console__(self, console, options):
        elapsed = time.perf_counter() - self.started
        yield _live_grid(
            self._spinner,
            Shimmer(self.label, base=None, glow=f"bold {TEAL}"),
            _bar(0, None, width=18, pulse=True),
            Text(f"{elapsed:.0f}s", style=MUTED),
        )
        for message in self.warnings:
            yield Text.assemble((f"  {ELBOW} ", MUTED), ("⚠ ", SAND), (message, MUTED))
