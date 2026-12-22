"""Terminal output with Rich: the console, tables and progress bars."""

import io
import os
import sys
import threading
from collections.abc import Generator, Iterable, Iterator
from contextlib import contextmanager
from typing import Any, TextIO

from rich.console import Console
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from rich.table import Table

console = Console()


def _fresh_stream(stream: TextIO) -> TextIO:
    """A new stream that writes to the same place, with its own lock and buffer."""
    return io.TextIOWrapper(
        io.FileIO(os.dup(stream.fileno()), "w", closefd=True),
        encoding=stream.encoding,
        errors=stream.errors,
        line_buffering=True,
    )


def _reset_console_after_fork() -> None:
    """Give a forked child process its own console and output streams.

    If the parent is writing to the terminal when it forks, the child inherits two
    locks that will never be released, because the thread holding them does not exist
    in the child. Either can cause a deadlock:

    1. `console._lock`, held by a Rich `Live` display while it refreshes.
    2. The lock inside `sys.stdout`'s `BufferedWriter`, held during a write. CPython
       does not reset io locks after a fork (python/cpython#50970).

    The live stack, render hooks and output buffer are also cleared, as they are for
    the parent's display.
    """
    console._lock = threading.RLock()
    console._record_buffer_lock = threading.RLock()
    del console._buffer[:]
    console._buffer_index = 0
    console._live_stack.clear()
    console._render_hooks.clear()

    # Rich's console uses sys.stdout unless told otherwise, so this also replaces the
    # console's stream.
    for name in ("stdout", "stderr"):
        stream = getattr(sys, name)
        try:
            setattr(sys, name, _fresh_stream(stream))
        except (AttributeError, OSError, ValueError):
            # Not a real file, e.g. when pytest is capturing output, so there is no
            # inherited BufferedWriter to replace.
            continue


if hasattr(os, "register_at_fork"):  # pragma: no branch - posix only
    os.register_at_fork(after_in_child=_reset_console_after_fork)


def table(*columns: str, title: str | None = None) -> Table:
    """Create an AIrsenal-styled Rich table."""
    output_table = Table(title=title, header_style="bold")
    for column in columns:
        output_table.add_column(column)
    return output_table


def price_str(price: int | None) -> str:
    """Format a player price (in tenths of a million) as e.g. ``£5.5m``."""
    return f"£{price / 10}m" if price is not None else "-"


def _new_progress(*, transient: bool = False) -> Progress:
    """Build a Progress instance with AIrsenal's standard styling.

    This uses the shared `console` rather than Rich's default one, as live displays on
    two different consoles would overwrite each other and flicker.
    """
    return Progress(
        TextColumn("[progress.description]{task.description}"),
        MofNCompleteColumn(),
        TaskProgressColumn(),
        BarColumn(),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
        transient=transient,
        console=console,
    )


def track(
    sequence: Iterable[Any],
    *,
    description: str = "Working...",
    total: float | None = None,
) -> Iterator[Any]:
    """Iterate over a sequence with a Rich progress bar."""
    with _new_progress() as progress:
        yield from progress.track(sequence, total=total, description=description)


@contextmanager
def progress_bar(*, transient: bool = False) -> Generator[Progress]:
    """Yield an AIrsenal-styled Rich Progress for tracking several tasks by hand."""
    with _new_progress(transient=transient) as progress:
        yield progress


def confirm(question: str, default: bool = True) -> bool:
    """
    Ask a yes/no question at the terminal.

    Args:
        default: The value to use for an empty or unrecognised answer.
    """
    suffix = "[Y/n]" if default else "[y/N]"
    answer = input(f"{question} {suffix} ").strip().lower()
    if default:
        return answer not in ("n", "no")
    return answer in ("y", "yes")
