"""
Multiprocessing utilities for the transfer search.

Sets the start method the search needs, and defines a queue with a length that can be
read on macOS and a watchdog that saves tracebacks if a worker gets stuck.
"""

import faulthandler
import multiprocessing
import os
import threading
import time
from multiprocessing.queues import JoinableQueue
from pathlib import Path
from typing import TYPE_CHECKING, TypeVar

from airsenal.core.env import airsenal_home

if TYPE_CHECKING:
    from multiprocessing.sharedctypes import Synchronized

DEFAULT_STALL_SECONDS = 120
STALL_SECONDS_ENV = "AIRSENAL_STALL_SECONDS"

# The type of the items on a `CustomQueue`. This is generic because core must not
# import the transfer search's types from the optimizer.
T = TypeVar("T")


def stall_seconds() -> int:
    """How long one task can take before `StallWatchdog` considers it stalled."""
    raw = os.environ.get(STALL_SECONDS_ENV)
    return int(raw) if raw else DEFAULT_STALL_SECONDS


def stall_dump_dir() -> Path:
    """Where `StallWatchdog` writes its tracebacks."""
    return airsenal_home() / "stalls"


def set_multiprocessing_start_method() -> None:
    """
    Force the `fork` start method on posix. No-op elsewhere.

    macOS defaults to `spawn`, which the transfer search doesn't work with because it
    passes local progress callbacks to its workers, which can't be pickled.

    `force=True` is needed because `set_start_method` raises an error if a method is
    already set, e.g. by an earlier `AIrsenalPipeline.run()` or replay gameweek, or by
    creating a Queue.
    """
    if os.name != "posix":
        return
    if multiprocessing.get_start_method(allow_none=True) == "fork":
        return
    multiprocessing.set_start_method("fork", force=True)


# The counter and queue below are adapted from
# https://github.com/keras-team/autokeras/issues/368 and
# https://gist.github.com/FanchenBao/d8577599c46eab1238a81857bb7277c9


class SharedCounter:
    """
    A counter that several processes can increment.

    A single read or write of a `multiprocessing.Value` is atomic, but `n += 1` is a
    read followed by a write, so a second process could read the old value before the
    first has written the new one. A lock is held during both to prevent this.

    From Eli Bendersky's blog:
    http://eli.thegreenplace.net/2012/01/04/shared-counter-with-pythons-multiprocessing/
    """

    def __init__(self, n: int = 0) -> None:
        self.count: Synchronized[int] = multiprocessing.Value("i", n)

    def increment(self, n: int = 1) -> None:
        """Increment the counter by n."""
        with self.count.get_lock():
            self.count.value += n

    @property
    def value(self) -> int:
        """The counter's current value."""
        return self.count.value


class CustomQueue(JoinableQueue[T]):
    """
    A `JoinableQueue` whose `qsize()` and `empty()` work on macOS.

    `Queue.qsize()` raises NotImplementedError on macOS, because it uses
    `sem_getvalue()`, which macOS does not implement. This uses a `SharedCounter`
    instead, updated on every `put()` and `get()`.

    `task_done()` and `join()`, from `JoinableQueue`, work on macOS and let the search
    know when all tasks are complete, including those added by other tasks.
    """

    def __init__(self) -> None:
        super().__init__(ctx=multiprocessing.get_context())
        self.size = SharedCounter(0)

    def put(self, obj: T, block: bool = True, timeout: float | None = None) -> None:
        self.size.increment(1)
        super().put(obj, block, timeout)

    def get(self, block: bool = True, timeout: float | None = None) -> T:
        self.size.increment(-1)
        return super().get(block, timeout)

    def qsize(self) -> int:
        """Number of items on the queue, from the shared counter."""
        return self.size.value

    def empty(self) -> bool:
        """Whether the queue is empty, from the shared counter."""
        return not self.qsize()


class StallWatchdog:
    """
    Write this process's tracebacks to a file if it stops making progress.

    A worker that deadlocks on a lock inherited from `fork` stays alive, so the run
    hangs with no error. The tracebacks show where it is stuck.

    The watchdog thread doesn't log anything, as it would also get stuck if the process
    is deadlocked on the console lock.

    Time spent waiting for something to be added to the queue is not counted.

    Args:
        name: Used in the dump's filename, e.g. `worker-3`.
        seconds: How long one task may take before it counts as stalled. Defaults
            to `AIRSENAL_STALL_SECONDS`, or `DEFAULT_STALL_SECONDS`.
        directory: Where to write dumps. Defaults to `stall_dump_dir()`.
    """

    def __init__(
        self,
        name: str,
        seconds: int | None = None,
        directory: Path | None = None,
    ) -> None:
        self.name = name
        self.seconds = seconds if seconds is not None else stall_seconds()
        self.directory = directory if directory is not None else stall_dump_dir()
        # None means idle, i.e. waiting for a task.
        self._started: float | None = None
        self._dumped = False
        self._lock = threading.Lock()

    def busy(self) -> None:
        """Record that a task has just started, and start the clock."""
        with self._lock:
            self._started = time.monotonic()
            self._dumped = False

    def idle(self) -> None:
        """Record that there is nothing to do, and stop the clock."""
        with self._lock:
            self._started = None
            self._dumped = False

    def _stalled_for(self) -> float:
        with self._lock:
            if self._started is None:
                return 0.0
            return time.monotonic() - self._started

    def _should_dump(self) -> bool:
        with self._lock:
            if self._started is None or self._dumped:
                return False
            if time.monotonic() - self._started < self.seconds:
                return False
            self._dumped = True
            return True

    def dump(self) -> Path:
        """Write every thread's traceback to a file, and return its path."""
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.directory / f"stalled_{self.name}_{os.getpid()}.txt"
        with path.open("w") as dump_file:
            dump_file.write(
                f"{self.name} (pid {os.getpid()}) spent {self._stalled_for():.0f}s "
                f"on a single task\n\n"
            )
            faulthandler.dump_traceback(file=dump_file, all_threads=True)
        return path

    def start(self) -> None:
        """Begin watching, on a daemon thread that dies with the process."""

        def watch() -> None:
            while True:
                time.sleep(min(5, max(1, self.seconds // 10)))
                if self._should_dump():
                    self.dump()

        threading.Thread(
            target=watch, daemon=True, name=f"{self.name}-watchdog"
        ).start()
