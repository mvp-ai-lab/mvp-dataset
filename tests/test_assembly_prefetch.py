"""Ordering, assembly thresholds, producer lifecycle and checkpoint atomicity."""

import threading
import time
from collections import deque

import pytest

from mvp_dataset.core.stages.assemble import _AssembleStageIterator
from mvp_dataset.core.stages.prefetch import AssemblyPrefetch, _PrefetchAssembleIterator


class Source:
    def __init__(self):
        self.index = 0

    def __iter__(self):
        return self

    def __next__(self):
        if self.index == 4:
            raise StopIteration
        result = self.index
        self.index += 1
        return result

    def state_dict(self):
        return {"index": self.index}

    def load_state_dict(self, state):
        self.index = state["index"]


class Assembler:
    def push(self, row):
        return [row * 10 + i for i in range(5)]

    def state_dict(self):
        return {}

    def finish(self, *, drop_last=False):
        return []

    def load_state_dict(self, state):
        assert state == {}


def iterator(source, *, max_samples=1, max_bytes=100, assembler=None, output_bytes=len, drop_last=False):
    base = _AssembleStageIterator(upstream=source, assembler=assembler or Assembler(), drop_last=drop_last)
    options = AssemblyPrefetch(max_samples=max_samples, max_bytes=max_bytes, output_bytes=output_bytes)

    class BoundedReady(deque):
        def append(self, entry):
            assert len(self) < max_samples
            # A complete assembly may cross the threshold; another cannot start.
            assert sum(size for _, size in self) < max_bytes
            super().append(entry)

    stream = _PrefetchAssembleIterator(base, options)
    stream.ready = BoundedReady()
    return stream


def test_finishes_next_sample_before_current_outputs_are_consumed():
    source = Source()
    stream = iterator(source)
    try:
        assert next(stream) == 0
        deadline = time.monotonic() + 3
        while not stream.ready and time.monotonic() < deadline:
            time.sleep(.01)
        assert len(stream.ready) == 1
        assert stream.ready[0][0] == list(range(10, 15))
        assert stream.base.pending_outputs == list(range(1, 5))
        assert stream.cached_bytes == 5
        assert source.index == 2
        assert list(stream) == list(range(1, 5)) + list(range(10, 15)) + list(range(20, 25)) + list(range(30, 35))
    finally:
        stream.close()


@pytest.mark.parametrize("max_bytes", [1, 5, 6])
def test_oversized_assemblies_are_processed_once_and_in_order(max_bytes):
    calls = []

    class CountedAssembler(Assembler):
        def push(self, row):
            calls.append(row)
            return super().push(row)

    source = Source()
    stream = iterator(source, max_bytes=max_bytes, assembler=CountedAssembler())
    try:
        assert list(stream) == [row * 10 + i for row in range(4) for i in range(5)]
        assert stream.cached_bytes == 0
        assert calls == list(range(4))
    finally:
        stream.close()


def test_pause_waits_for_inflight_sample_and_checkpoint_resumes_with_or_without_prefetch():
    started = threading.Event()
    release = threading.Event()

    class BlockedAssembler(Assembler):
        def push(self, row):
            if row == 1:
                started.set()
                assert release.wait(3)
            return super().push(row)

    source = Source()
    stream = iterator(source, assembler=BlockedAssembler())
    try:
        assert next(stream) == 0
        assert started.wait(3)
        frozen = threading.Event()
        thread = threading.Thread(target=lambda: (stream.pause_for_snapshot(), frozen.set()))
        thread.start()
        assert not frozen.wait(.03)
        release.set()
        assert frozen.wait(3)
        thread.join()
        upstream = source.state_dict()
        state = stream.state_dict()
        stream.resume_after_snapshot()
        expected = list(stream)
        for enabled in (True, False):
            restored_source = Source()
            restored_source.load_state_dict(upstream)
            if enabled:
                restored = iterator(restored_source)
            else:
                restored = _AssembleStageIterator(upstream=restored_source, assembler=Assembler(), drop_last=False)
            restored.load_state_dict(state)
            try:
                assert list(restored) == expected
            finally:
                if enabled:
                    restored.close()
    finally:
        stream.close()


@pytest.mark.parametrize("drop_last", [False, True])
def test_oversized_assembly_preserves_state_and_finish(drop_last):
    class StatefulAssembler(Assembler):
        def __init__(self):
            self.total = 0

        def push(self, row):
            self.total += row
            return [self.total] * 5

        def finish(self, *, drop_last=False):
            return [] if drop_last else [self.total + 100]

        def state_dict(self):
            return {"total": self.total}

        def load_state_dict(self, state):
            self.total = state["total"]

    stream = iterator(Source(), max_bytes=1, assembler=StatefulAssembler(), drop_last=drop_last)
    try:
        expected = [0] * 5 + [1] * 5 + [3] * 5 + [6] * 5
        assert list(stream) == expected + ([] if drop_last else [106])
    finally:
        stream.close()


@pytest.mark.parametrize("operation", ["next", "checkpoint"])
def test_producer_failure_is_raised_once_and_closes_stage(operation):
    class FailedAssembler(Assembler):
        def push(self, row):
            if row == 1:
                raise ValueError("failed future sample")
            return super().push(row)

    stream = iterator(Source(), assembler=FailedAssembler())
    try:
        assert [next(stream) for _ in range(5)] == list(range(5))
        with stream.cv:
            assert stream.cv.wait_for(lambda: stream.error is not None, timeout=3)
        stream.pause_for_snapshot()
        with pytest.raises(ValueError, match="failed future sample"):
            next(stream) if operation == "next" else stream.state_dict()
        assert stream.closed
        assert stream.error is None
        assert not stream.thread.is_alive()
        with pytest.raises(StopIteration):
            next(stream)
        with pytest.raises(RuntimeError, match="closed assembly prefetch"):
            stream.state_dict()
    finally:
        stream.close()


def test_close_stops_producer_and_ends_iteration():
    stream = iterator(Source())
    assert next(stream) == 0
    stream.close()
    assert not stream.thread.is_alive()
    with pytest.raises(StopIteration):
        next(stream)


def test_close_waits_for_inflight_assembly_and_joins_producer():
    started = threading.Event()
    release = threading.Event()
    closed = threading.Event()

    class BlockedAssembler(Assembler):
        def push(self, row):
            if row == 1:
                started.set()
                assert release.wait(3)
            return super().push(row)

    stream = iterator(Source(), assembler=BlockedAssembler())
    closer = threading.Thread(target=lambda: (stream.close(), closed.set()))
    try:
        assert next(stream) == 0
        assert started.wait(3)
        closer.start()
        assert not closed.wait(.03)
        release.set()
        assert closed.wait(3)
        assert not stream.thread.is_alive()
        with pytest.raises(StopIteration):
            next(stream)
    finally:
        release.set()
        if closer.ident is not None:
            closer.join()
        stream.close()


def test_restore_drains_checkpointed_outputs_before_admitting_another_sample():
    source = Source()
    stream = iterator(source)
    try:
        assert next(stream) == 0
        deadline = time.monotonic() + 3
        while not stream.ready and time.monotonic() < deadline:
            time.sleep(.01)
        assert len(stream.ready) == 1
        stream.pause_for_snapshot()
        cursor = source.state_dict()
        state = stream.state_dict()
        assert len(state["pending_outputs"]) == 9
    finally:
        stream.close()
    restored_source = Source()
    restored_source.load_state_dict(cursor)
    restored = iterator(restored_source)
    restored.load_state_dict(state)
    try:
        assert [next(restored) for _ in range(9)] == list(range(1, 5)) + list(range(10, 15))
        assert restored_source.index == 2
        assert restored.thread is None
        assert list(restored) == list(range(20, 25)) + list(range(30, 35))
    finally:
        restored.close()


@pytest.mark.parametrize("saved_count", [0, 1, 2])
@pytest.mark.parametrize("restored_count", [0, 1, 2])
def test_resume_preserves_all_outputs_when_prefetch_count_changes(saved_count, restored_count):
    def build(source, count):
        if count:
            return iterator(source, max_samples=count)
        return _AssembleStageIterator(upstream=source, assembler=Assembler(), drop_last=False)

    source = Source()
    stream = build(source, saved_count)
    try:
        assert next(stream) == 0
        if saved_count:
            deadline = time.monotonic() + 3
            with stream.cv:
                assert stream.cv.wait_for(lambda: len(stream.ready) == saved_count,
                                          timeout=max(0, deadline - time.monotonic()))
            stream.pause_for_snapshot()
            assert len(stream.ready) == saved_count
            assert stream.cached_bytes == saved_count * 5
        cursor = source.state_dict()
        state = stream.state_dict()
        assert len(state["pending_outputs"]) == 4 + saved_count * 5
    finally:
        if saved_count:
            stream.close()
    restored_source = Source()
    restored_source.load_state_dict(cursor)
    restored = build(restored_source, restored_count)
    restored.load_state_dict(state)
    try:
        pending = len(state["pending_outputs"])
        observed = [next(restored) for _ in range(pending)]
        # A larger saved cache must drain before the new count admits raw rows.
        assert restored_source.state_dict() == cursor
        if restored_count:
            assert restored.thread is None
        observed.extend(restored)
        assert observed == [row * 10 + i for row in range(4) for i in range(5)][1:]
    finally:
        if restored_count:
            restored.close()


@pytest.mark.parametrize("max_bytes,expected_count", [(5, 1), (6, 2)])
def test_producer_waits_for_byte_capacity_before_reading(max_bytes, expected_count):
    release = threading.Event()
    calls = []

    class GatedAssembler(Assembler):
        def push(self, row):
            if row == 1:
                assert release.wait(3)
            calls.append(row)
            return super().push(row)

    source = Source()
    stream = iterator(source, max_samples=3, max_bytes=max_bytes, assembler=GatedAssembler())
    try:
        assert next(stream) == 0
        release.set()
        with stream.cv:
            assert stream.cv.wait_for(lambda: len(stream.ready) == expected_count, timeout=3)
        stream.pause_for_snapshot()
        assert source.index == 1 + expected_count
        assert calls == list(range(1 + expected_count))
        assert stream.cached_bytes == 5 * expected_count
        stream.resume_after_snapshot()
        assert list(stream) == [row * 10 + i for row in range(4) for i in range(5)][1:]
        assert stream.cached_bytes == 0
    finally:
        release.set()
        stream.close()


def test_iteration_does_not_snapshot_or_restore_upstream_or_assembler():
    class UnsnapshotableSource(Source):
        def state_dict(self):
            pytest.fail("iteration must not snapshot upstream")

        def load_state_dict(self, state):
            pytest.fail("iteration must not rewind upstream")

    class UnsnapshotableAssembler(Assembler):
        def state_dict(self):
            pytest.fail("iteration must not snapshot assembler")

        def load_state_dict(self, state):
            pytest.fail("iteration must not rewind assembler")

    stream = iterator(UnsnapshotableSource(), assembler=UnsnapshotableAssembler(), max_bytes=1)
    try:
        assert list(stream) == [row * 10 + i for row in range(4) for i in range(5)]
    finally:
        stream.close()


@pytest.mark.parametrize("limits", [{"max_samples": 0}, {"max_bytes": 0}, {"max_samples": -1}, {"max_bytes": -1}])
def test_configuration_rejects_nonpositive_limits(limits):
    with pytest.raises(ValueError, match="Assembly prefetch limits must be positive"):
        AssemblyPrefetch(**{"max_samples": 1, "max_bytes": 1, **limits}, output_bytes=len)


def test_configuration_requires_output_counter():
    with pytest.raises(TypeError, match="output byte counter"):
        AssemblyPrefetch(max_samples=1, max_bytes=1, output_bytes=None)


@pytest.mark.parametrize("size", [-1, None, 1.5])
def test_invalid_output_size_closes_stage(size):
    stream = iterator(Source(), output_bytes=lambda _: size)
    with pytest.raises(ValueError, match="output byte counter"):
        next(stream)
    assert stream.closed
    assert not stream.thread.is_alive()
    with pytest.raises(StopIteration):
        next(stream)


def test_finish_failure_closes_stage_and_is_raised_once():
    class FailedFinish(Assembler):
        def finish(self, *, drop_last=False):
            raise ValueError("finish failed")

    stream = iterator(iter(()), assembler=FailedFinish())
    with pytest.raises(ValueError, match="finish failed"):
        next(stream)
    assert stream.closed
    assert not stream.thread.is_alive()
    with pytest.raises(StopIteration):
        next(stream)
