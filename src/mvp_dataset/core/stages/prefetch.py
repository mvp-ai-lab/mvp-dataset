"""Assembly prefetch thresholds using the ordinary assemble resume format."""

from __future__ import annotations

import threading
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class AssemblyPrefetch:
    """Limit the number and retained bytes of prefetched assemblies per iterator.

    The producer waits before reading another input when either limit is reached.
    ``output_bytes`` measures a complete input's outputs, so the last assembly
    can exceed ``max_bytes``. Current consumer outputs, assembler internal state
    and transient allocations are excluded; this is not a total memory limit.
    Performance options are excluded from stage identity and checkpoint format.
    """

    max_samples: int
    max_bytes: int
    output_bytes: Callable[[list[object]], int]

    def __post_init__(self) -> None:
        """Reject unbounded or unusable prefetch configurations."""
        if self.max_samples < 1 or self.max_bytes < 1:
            raise ValueError("Assembly prefetch limits must be positive")
        if not callable(self.output_bytes):
            raise TypeError("Assembly prefetch requires an output byte counter")


class _PrefetchAssembleIterator:
    """Assemble complete future inputs while downstream consumes current outputs."""

    def __init__(self, base, config):
        self.base = base
        self.upstream = base.upstream
        self.config = config
        self.ready = deque()
        self.cached_bytes = 0
        self.cv = threading.Condition()
        self.thread = None
        self.busy = False
        self.paused = False
        self.closed = False
        self.finished = False
        self.finish_done = False
        self.error = None
        self.restored_pending = False
        node = self.upstream
        while node is not None:
            if hasattr(node, "pause_for_snapshot"):
                raise ValueError("Only one background assembly stage is supported per source pipeline")
            node = getattr(node, "upstream", None)

    def __iter__(self):
        return self

    def start(self):
        if self.thread is None and not self.finished:
            self.thread = threading.Thread(target=self.produce, name="assembly-prefetch", daemon=True)
            self.thread.start()

    def produce(self):
        while True:
            with self.cv:
                while not self.closed and (
                    self.paused or len(self.ready) >= self.config.max_samples
                    or self.cached_bytes >= self.config.max_bytes
                ):
                    self.cv.wait()
                if self.closed:
                    return
                self.busy = True
            try:
                row = next(self.upstream)
                outputs = list(self.base.assembler.push(row))
                size = self.config.output_bytes(outputs)
                if not isinstance(size, int) or size < 0:
                    raise ValueError("Assembly output byte counter must return a non-negative integer")
                del row
                with self.cv:
                    self.ready.append((outputs, size))
                    del outputs
                    self.cached_bytes += size
                    self.busy = False
                    self.cv.notify_all()
            except StopIteration:
                with self.cv:
                    self.finished = True
                    self.busy = False
                    self.cv.notify_all()
                return
            except BaseException as exc:
                with self.cv:
                    self.error = exc
                    self.busy = False
                    self.cv.notify_all()
                return

    def __next__(self):
        if self.closed:
            raise StopIteration
        if self.restored_pending:
            # The legacy checkpoint flattens current and speculative chunks.
            # Drain them before admitting another input, avoiding an extra
            # unaccounted future document after restoring that opaque buffer.
            if self.base.pending_outputs:
                return self.base.pending_outputs.pop(0)
            self.restored_pending = False
        self.start()
        while not self.base.pending_outputs:
            error = None
            finish = False
            with self.cv:
                while (not self.ready and not self.finished
                       and self.error is None and not self.closed):
                    self.cv.wait()
                if self.closed:
                    raise StopIteration
                if self.ready:
                    chunks, size = self.ready.popleft()
                    self.cached_bytes -= size
                    self.base.pending_outputs = chunks
                    self.cv.notify_all()
                elif self.error is not None:
                    error, self.error = self.error, None
                else:
                    if self.finish_done:
                        raise StopIteration
                    self.finish_done = True
                    finish = True
            if error is not None:
                self.close()
                raise error
            if finish:
                try:
                    self.base.pending_outputs = list(self.base.assembler.finish(drop_last=self.base.drop_last))
                except BaseException:
                    self.close()
                    raise
        return self.base.pending_outputs.pop(0)

    def pause_for_snapshot(self):
        with self.cv:
            self.paused = True
            while self.busy:
                self.cv.wait()

    def resume_after_snapshot(self):
        with self.cv:
            self.paused = False
            self.cv.notify_all()

    def state_dict(self):
        with self.cv:
            error, self.error = self.error, None
            if error is None:
                if self.closed:
                    raise RuntimeError("Cannot checkpoint a closed assembly prefetch stage")
                if self.busy:
                    raise RuntimeError("Pause assembly prefetch before taking a pipeline checkpoint")
                pending = list(self.base.pending_outputs)
                for chunks, _ in self.ready:
                    pending.extend(chunks)
                return {
                    "assembler_state": self.base.assembler.state_dict(),
                    "pending_outputs": pending,
                    "finished": self.finished and self.finish_done,
                }
        self.close()
        raise error

    def load_state_dict(self, state):
        if self.thread is not None and self.thread.is_alive():
            raise RuntimeError("Stop background assembly before restoring its upstream cursor")
        self.base.load_state_dict(state)
        self.restored_pending = bool(self.base.pending_outputs)
        self.ready.clear()
        self.cached_bytes = 0
        self.thread = None
        self.busy = False
        self.paused = False
        self.closed = False
        self.error = None
        self.finished = self.base.finished
        self.finish_done = self.base.finished

    def stop_for_restore(self):
        self.close()

    def close(self):
        with self.cv:
            self.closed = True
            self.cv.notify_all()
        if self.thread is not None:
            self.thread.join()
