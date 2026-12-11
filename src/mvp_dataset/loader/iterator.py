"""TorchLoader iterator and resume merge logic."""

from __future__ import annotations

import copy
import dataclasses
import types
from collections import deque
from collections.abc import Iterable
from typing import TYPE_CHECKING

from ..core.resume import ResumeStateError, Stateful, UnsupportedResume, checkpoint
from ._worker import (
    _ResumeTrackingDataset,
    _WorkerDone,
    _WorkerItem,
    _WorkerPaused,
    _WorkerState,
)

try:
    import torch
except ModuleNotFoundError:
    torch = None  # type: ignore[assignment]

if TYPE_CHECKING:
    from .torch_loader import TorchLoader

_PASSTHROUGH_TYPES = (type(None), bool, int, float, complex, str, bytes, bytearray, memoryview, range)
_SKIP_CUSTOM_TYPES = (
    type,
    types.ModuleType,
    types.FunctionType,
    types.MethodType,
    types.BuiltinFunctionType,
    types.BuiltinMethodType,
)


def _normalize_loader_identity(identity_payload: object) -> object:
    """Return a non-mutating copy of a loader identity without legacy non-semantic fields."""
    if not isinstance(identity_payload, dict):
        return identity_payload
    loader_identity = identity_payload.get("loader")
    if not isinstance(loader_identity, dict) or "prefetch_factor" not in loader_identity:
        return identity_payload
    normalized_loader = {key: value for key, value in loader_identity.items() if key != "prefetch_factor"}
    return {**identity_payload, "loader": normalized_loader}


def _is_shared_cpu_tensor(value: object) -> bool:
    if torch is None or not isinstance(value, torch.Tensor):
        return False
    if value.device.type != "cpu":
        return False
    try:
        untyped_storage = getattr(value, "untyped_storage", None)
        if callable(untyped_storage):
            return bool(untyped_storage().is_shared())
    except (RuntimeError, NotImplementedError):
        pass
    return bool(value.is_shared())


def _clone_shared_cpu_tensor(tensor: object) -> object:
    cloned = tensor.detach().clone()
    if tensor.requires_grad:
        cloned.requires_grad_(True)
    return cloned


def detach_shm_tensors(value: object) -> object:
    """Clone CPU shared-memory tensors inside common containers into private heap memory."""
    if torch is None:
        return value
    return _detach_shm_tensors(value, memo={}, visiting=set(), cyclic_hits=set())


def _detach_shm_tensors(
    value: object,
    *,
    memo: dict[int, object],
    visiting: set[int],
    cyclic_hits: set[int],
) -> object:
    if isinstance(value, _PASSTHROUGH_TYPES):
        return value
    if torch is not None and isinstance(value, torch.Tensor):
        if not _is_shared_cpu_tensor(value):
            return value
        obj_id = id(value)
        if obj_id in memo:
            return memo[obj_id]
        cloned = _clone_shared_cpu_tensor(value)
        memo[obj_id] = cloned
        return cloned

    obj_id = id(value)
    if obj_id in memo:
        return memo[obj_id]
    if obj_id in visiting:
        cyclic_hits.add(obj_id)
        return value

    if type(value) is dict:
        out_dict: dict[object, object] = {}
        memo[obj_id] = out_dict
        changed = False
        for key, item in value.items():
            new_key = _detach_shm_tensors(key, memo=memo, visiting=visiting, cyclic_hits=cyclic_hits)
            new_item = _detach_shm_tensors(item, memo=memo, visiting=visiting, cyclic_hits=cyclic_hits)
            if new_key is not key or new_item is not item:
                changed = True
            out_dict[new_key] = new_item
        if not changed:
            memo[obj_id] = value
            return value
        return out_dict

    if isinstance(value, dict):
        visiting.add(obj_id)
        try:
            pairs = [
                (
                    _detach_shm_tensors(key, memo=memo, visiting=visiting, cyclic_hits=cyclic_hits),
                    _detach_shm_tensors(item, memo=memo, visiting=visiting, cyclic_hits=cyclic_hits),
                )
                for key, item in value.items()
            ]
        finally:
            visiting.remove(obj_id)
        if all(
            new_key is old_key and new_item is old_item
            for (new_key, new_item), (old_key, old_item) in zip(pairs, value.items(), strict=True)
        ):
            memo[obj_id] = value
            return value
        out_subdict = copy.copy(value)
        out_subdict.clear()
        memo[obj_id] = out_subdict
        if obj_id in cyclic_hits:
            pairs = [
                (
                    _detach_shm_tensors(key, memo=memo, visiting=visiting, cyclic_hits=cyclic_hits),
                    _detach_shm_tensors(item, memo=memo, visiting=visiting, cyclic_hits=cyclic_hits),
                )
                for key, item in value.items()
            ]
        out_subdict.update(pairs)
        return out_subdict

    if type(value) is list:
        out_list: list[object] = []
        memo[obj_id] = out_list
        changed = False
        for item in value:
            new_item = _detach_shm_tensors(item, memo=memo, visiting=visiting, cyclic_hits=cyclic_hits)
            if new_item is not item:
                changed = True
            out_list.append(new_item)
        if not changed:
            memo[obj_id] = value
            return value
        return out_list

    if isinstance(value, list):
        visiting.add(obj_id)
        try:
            items = [_detach_shm_tensors(item, memo=memo, visiting=visiting, cyclic_hits=cyclic_hits) for item in value]
        finally:
            visiting.remove(obj_id)
        if all(new_item is old_item for new_item, old_item in zip(items, value, strict=True)):
            memo[obj_id] = value
            return value
        out_sublist = copy.copy(value)
        memo[obj_id] = out_sublist
        if obj_id in cyclic_hits:
            items = [_detach_shm_tensors(item, memo=memo, visiting=visiting, cyclic_hits=cyclic_hits) for item in value]
        out_sublist[:] = items
        return out_sublist

    if isinstance(value, deque):
        visiting.add(obj_id)
        try:
            items = [_detach_shm_tensors(item, memo=memo, visiting=visiting, cyclic_hits=cyclic_hits) for item in value]
        finally:
            visiting.remove(obj_id)
        if all(new_item is old_item for new_item, old_item in zip(items, value, strict=True)):
            memo[obj_id] = value
            return value
        out_deque = type(value)(maxlen=value.maxlen)
        memo[obj_id] = out_deque
        if obj_id in cyclic_hits:
            items = [_detach_shm_tensors(item, memo=memo, visiting=visiting, cyclic_hits=cyclic_hits) for item in value]
        out_deque.extend(items)
        return out_deque

    if isinstance(value, tuple):
        visiting.add(obj_id)
        try:
            items = [_detach_shm_tensors(item, memo=memo, visiting=visiting, cyclic_hits=cyclic_hits) for item in value]
        finally:
            visiting.remove(obj_id)
        if all(new_item is old_item for new_item, old_item in zip(items, value, strict=True)):
            memo[obj_id] = value
            return value
        if type(value) is tuple:
            out_tuple: tuple[object, ...] = tuple(items)
        elif hasattr(type(value), "_fields") and hasattr(type(value), "_make"):
            out_tuple = type(value)._make(items)
        else:
            out_tuple = type(value)(items)
        memo[obj_id] = out_tuple
        return out_tuple

    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        visiting.add(obj_id)
        try:
            updates: dict[str, object] = {}
            field_names = [field.name for field in dataclasses.fields(value) if hasattr(value, field.name)]
            for name in field_names:
                old_val = getattr(value, name)
                new_val = _detach_shm_tensors(old_val, memo=memo, visiting=visiting, cyclic_hits=cyclic_hits)
                if new_val is not old_val:
                    updates[name] = new_val
            instance_dict = getattr(value, "__dict__", None)
            extra_keys = (
                [key for key in instance_dict if key not in field_names] if isinstance(instance_dict, dict) else []
            )
            for key in extra_keys:
                old_val = instance_dict[key]
                new_val = _detach_shm_tensors(old_val, memo=memo, visiting=visiting, cyclic_hits=cyclic_hits)
                if new_val is not old_val:
                    updates[key] = new_val
        finally:
            visiting.remove(obj_id)
        if not updates:
            memo[obj_id] = value
            return value
        cloned_dc = copy.copy(value)
        memo[obj_id] = cloned_dc
        if obj_id in cyclic_hits:
            for name in field_names:
                new_val = _detach_shm_tensors(
                    getattr(value, name), memo=memo, visiting=visiting, cyclic_hits=cyclic_hits
                )
                object.__setattr__(cloned_dc, name, new_val)
            if isinstance(instance_dict, dict):
                for key in extra_keys:
                    new_val = _detach_shm_tensors(
                        instance_dict[key], memo=memo, visiting=visiting, cyclic_hits=cyclic_hits
                    )
                    object.__setattr__(cloned_dc, key, new_val)
        else:
            for key, new_val in updates.items():
                object.__setattr__(cloned_dc, key, new_val)
        return cloned_dc

    if not isinstance(value, _SKIP_CUSTOM_TYPES):
        instance_dict = getattr(value, "__dict__", None)
        if isinstance(instance_dict, dict):
            visiting.add(obj_id)
            try:
                updates = {}
                for key, old_val in instance_dict.items():
                    new_val = _detach_shm_tensors(old_val, memo=memo, visiting=visiting, cyclic_hits=cyclic_hits)
                    if new_val is not old_val:
                        updates[key] = new_val
            finally:
                visiting.remove(obj_id)
            if not updates:
                memo[obj_id] = value
                return value
            cloned_obj = copy.copy(value)
            memo[obj_id] = cloned_obj
            if obj_id in cyclic_hits:
                for key, old_val in instance_dict.items():
                    new_val = _detach_shm_tensors(old_val, memo=memo, visiting=visiting, cyclic_hits=cyclic_hits)
                    object.__setattr__(cloned_obj, key, new_val)
            else:
                for key, new_val in updates.items():
                    object.__setattr__(cloned_obj, key, new_val)
            return cloned_obj

    return value


class _ResumeMergeIterator:
    """Iterator that merges resumed worker streams in deterministic order."""

    def __init__(
        self,
        stream: Iterable[object],
        *,
        num_workers: int,
        next_worker: int,
        pending_outputs: dict[str, list[object]],
        snapshot_request: object,
        prefetch_factor: int | None = None,
        worker_limits: object | None = None,
    ) -> None:
        """Initialize the object."""
        self.stream = iter(stream)
        self.num_workers = num_workers
        # Only exhausted workers need a persistent cursor: they cannot answer
        # another snapshot request. Live worker snapshots belong to the caller,
        # not to this iterator between saves (nor to its resume bootstrap).
        self._finished_worker_states: dict[str, dict[str, object]] = {}
        self.next_worker = next_worker
        self.snapshot_request = snapshot_request
        self.snapshot_id = 0
        self.buffers: dict[int, deque[object]] = {
            worker_id: deque(detach_shm_tensors(item) for item in pending_outputs.get(str(worker_id), []))
            for worker_id in range(num_workers)
        }
        self.done: set[int] = set()
        self._prefetch_factor = prefetch_factor
        self._worker_limits = worker_limits
        self._initial_pending = [len(self.buffers[worker_id]) for worker_id in range(num_workers)]
        self._consumed = [0] * num_workers

    def __iter__(self) -> _ResumeMergeIterator:
        """Return the iterator object."""
        return self

    def __next__(self) -> object:
        """Return the next output item."""
        while True:
            worker_id = self._next_worker_with_buffer()
            if worker_id is not None:
                item = self.buffers[worker_id].popleft()
                self._record_consumed(worker_id)
                self.next_worker = self._advance_worker(worker_id)
                return item

            needed_worker = self._next_needed_worker()
            previous_limit: int | None = None
            if needed_worker is not None and self._worker_limits is not None and self._prefetch_factor is not None:
                target_limit = self._target_limit(needed_worker, extra=1)
                current_limit = self._worker_limits[needed_worker]
                if target_limit > current_limit:
                    previous_limit = current_limit
                    self._set_worker_limit(needed_worker, target_limit)

            # _WorkerDone precedes native DataLoader exhaustion; consume the
            # native StopIteration so non-persistent workers are shut down.
            try:
                item = next(self.stream)
            except BaseException:
                if needed_worker is not None and previous_limit is not None:
                    self._set_worker_limit(needed_worker, previous_limit)
                raise
            if isinstance(item, _WorkerItem):
                self.buffers[item.worker_id].append(detach_shm_tensors(item.item))
            elif isinstance(item, _WorkerState):
                # Prefetched acknowledgements from an earlier save may arrive
                # after release. They are not needed for live training.
                continue
            elif isinstance(item, _WorkerPaused):
                continue
            elif isinstance(item, _WorkerDone):
                self._finished_worker_states[str(item.worker_id)] = item.state
                self.done.add(item.worker_id)
                if item.worker_id == self.next_worker:
                    self.next_worker = self._advance_worker(item.worker_id)
            else:
                raise ResumeStateError(
                    f"[InvalidTorchLoaderResumeItem] expected resume envelope, got={type(item).__name__}"
                )

    def state_dict(self) -> dict[str, object]:
        """Return the resumable loader merge state."""
        # A worker may not observe the release between two consecutive saves.
        # Distinct generations still require it to acknowledge the new request.
        self.snapshot_id += 1
        worker_states = dict(self._finished_worker_states)
        waiting_for = {worker_id for worker_id in range(self.num_workers) if worker_id not in self.done}
        self.snapshot_request.value = self.snapshot_id
        try:
            while waiting_for:
                item = next(self.stream)
                if isinstance(item, _WorkerItem):
                    self.buffers[item.worker_id].append(detach_shm_tensors(item.item))
                elif isinstance(item, _WorkerState):
                    if item.snapshot_id == self.snapshot_id:
                        worker_states[str(item.worker_id)] = item.state
                        waiting_for.discard(item.worker_id)
                elif isinstance(item, _WorkerPaused):
                    continue
                elif isinstance(item, _WorkerDone):
                    self._finished_worker_states[str(item.worker_id)] = item.state
                    worker_states[str(item.worker_id)] = item.state
                    self.done.add(item.worker_id)
                    waiting_for.discard(item.worker_id)
                else:
                    raise ResumeStateError(
                        f"[InvalidTorchLoaderResumeItem] expected resume control item, got={type(item).__name__}"
                    )
        finally:
            # Freeze every live worker that answered this snapshot at its exact
            # produced count before clearing snapshot_request so queued tasks
            # return _WorkerPaused instead of inflating buffers across saves.
            if self._worker_limits is not None:
                for worker_id in range(self.num_workers):
                    if worker_id not in self.done and worker_id not in waiting_for:
                        produced = max(
                            0,
                            self._consumed[worker_id] - self._initial_pending[worker_id] + len(self.buffers[worker_id]),
                        )
                        self._set_worker_limit(worker_id, produced)
            self.snapshot_request.value = 0
        return {
            "next_worker": self.next_worker,
            "workers": worker_states,
            "pending_outputs": {str(worker_id): list(buffer) for worker_id, buffer in self.buffers.items() if buffer},
        }

    def _target_limit(self, worker_id: int, *, extra: int = 0) -> int:
        assert self._prefetch_factor is not None
        return max(0, self._consumed[worker_id] - self._initial_pending[worker_id] + extra + self._prefetch_factor)

    def _set_worker_limit(self, worker_id: int, limit: int) -> None:
        if self._worker_limits is not None:
            self._worker_limits[worker_id] = limit

    def _record_consumed(self, worker_id: int) -> None:
        self._consumed[worker_id] += 1
        if self._worker_limits is not None and self._prefetch_factor is not None and not self.buffers[worker_id]:
            self._set_worker_limit(worker_id, self._target_limit(worker_id))

    def _next_needed_worker(self) -> int | None:
        """Return the first non-exhausted worker in turn order with an empty buffer."""
        for offset in range(self.num_workers):
            worker_id = (self.next_worker + offset) % self.num_workers
            if self.buffers[worker_id]:
                return None
            if worker_id in self.done:
                continue
            return worker_id
        return None

    def _next_worker_with_buffer(self) -> int | None:
        """Return the next worker id that has buffered outputs."""
        for offset in range(self.num_workers):
            worker_id = (self.next_worker + offset) % self.num_workers
            if self.buffers[worker_id]:
                return worker_id
            if worker_id in self.done:
                continue
            return None
        return None

    def _advance_worker(self, worker_id: int) -> int:
        """Advance to the next worker that may still produce output."""
        for offset in range(1, self.num_workers + 1):
            candidate = (worker_id + offset) % self.num_workers
            if self.buffers[candidate] or candidate not in self.done:
                return candidate
        return worker_id


class _TorchLoaderIterator:
    """Materialized iterator for one TorchLoader execution."""

    def __init__(self, loader: TorchLoader) -> None:
        """Initialize the object."""
        self.loader = loader
        self.num_yielded = 0
        self._exhausted = False
        pending = loader._peek_pending_state()
        worker_states, next_worker, pending_outputs, stage_states = self._parse_live_state(pending)
        worker_count = loader._state_worker_count()
        initial_limits = [
            0 if pending_outputs.get(str(worker_id)) else loader._prefetch_factor for worker_id in range(worker_count)
        ]
        self.snapshot_request = loader._multiprocessing_snapshot_request()
        self.worker_limits = loader._multiprocessing_worker_limits(initial_limits)
        tracking_dataset = _ResumeTrackingDataset(
            loader._dataset,
            worker_states,
            self.snapshot_request,
            loader._batch_size,
            loader._drop_last,
            loader._collate_fn,
            worker_limits=self.worker_limits,
        )
        self.merge_stream = _ResumeMergeIterator(
            loader._build_torch_dataloader(
                dataset=tracking_dataset,
                resume_tracking=True,
            ),
            num_workers=worker_count,
            next_worker=next_worker,
            pending_outputs=pending_outputs,
            snapshot_request=self.snapshot_request,
            prefetch_factor=loader._prefetch_factor,
            worker_limits=self.worker_limits,
        )

        stream: Iterable[object] = self.merge_stream
        self.stages: list[object] = []
        for stage in loader._stages:
            stream = stage(stream)
            self.stages.append(stream if isinstance(stream, Stateful) else stage)
        if stage_states is not None:
            self._load_stage_state(stage_states)
        self.stream = iter(stream)
        # Multi-process DataLoader iterator construction has already handed the
        # bootstrap to forked/spawned workers. Its parent-side dataset copy must
        # not retain every worker's old graph. With zero workers __iter__ is lazy:
        # the wrapper itself releases the bootstrap after restoring its dataset.
        if loader._num_workers > 0:
            tracking_dataset.release_worker_states()
        if pending is not None:
            self.loader._take_pending_state()

    def __iter__(self) -> _TorchLoaderIterator:
        """Return the iterator object."""
        return self

    def __next__(self) -> object:
        """Return the next output item."""
        try:
            item = next(self.stream)
        except StopIteration:
            self._exhausted = True
            raise
        self.num_yielded += 1
        return item

    def state_dict(self) -> dict[str, object]:
        """Return a full resume envelope for this live iterator."""
        return checkpoint(self.loader.identity(), None if self._exhausted else self.live_state())

    def live_state(self) -> dict[str, object]:
        return {
            "num_yielded": self.num_yielded,
            "stages": self._stage_states(),
            "loader": self.merge_stream.state_dict(),
        }

    def load_state_dict(self, state: object) -> None:
        """Restore loader-side stage state on this live iterator.

        Worker streams are established at construction; restore them via
        ``TorchLoader.load_state_dict`` + ``iter(loader)``.
        """
        if isinstance(state, dict) and "identity" in state and "state" in state and "version" in state:
            from ..core.resume import check_identity, parse_checkpoint

            expected, inner = parse_checkpoint(state)
            check_identity(_normalize_loader_identity(expected), self.loader.identity())
            if inner is None:
                raise ResumeStateError("[InvalidResumeState] live iterator cannot load state=None")
            state = inner
        if not isinstance(state, dict):
            raise ResumeStateError("[InvalidResumeState] live state must be a dict")
        if "identity" in state:
            raise ResumeStateError("[InvalidResumeState] live state must not contain identity")
        num_yielded = state.get("num_yielded")
        if not isinstance(num_yielded, int) or num_yielded < 0:
            raise ResumeStateError("[InvalidResumeState] num_yielded must be a non-negative integer")
        stages = state.get("stages")
        if not isinstance(stages, list) or len(stages) != len(self.loader._stages):
            raise ResumeStateError("[InvalidResumeState] loader stage count does not match")
        self.num_yielded = num_yielded
        self._exhausted = False
        self._load_stage_state(stages)

    def _parse_live_state(
        self,
        state: object | None,
    ) -> tuple[dict[str, dict[str, object]], int, dict[str, list[object]], list[object] | None]:
        if state is None:
            return {}, 0, {}, None
        if not isinstance(state, dict):
            raise ResumeStateError("[InvalidResumeState] live state must be a dict")
        if "identity" in state:
            raise ResumeStateError("[InvalidResumeState] live state must not contain identity")
        num_yielded = state.get("num_yielded")
        if not isinstance(num_yielded, int) or num_yielded < 0:
            raise ResumeStateError("[InvalidResumeState] num_yielded must be a non-negative integer")
        loader_state = state.get("loader")
        if not isinstance(loader_state, dict):
            raise ResumeStateError("[InvalidResumeState] loader state must be a dict")
        next_worker = loader_state.get("next_worker")
        if not isinstance(next_worker, int) or next_worker < 0 or next_worker >= self.loader._state_worker_count():
            raise ResumeStateError("[InvalidResumeState] next_worker is out of range")
        workers = loader_state.get("workers")
        if not isinstance(workers, dict):
            raise ResumeStateError("[InvalidResumeState] workers must be a dict")
        pending_outputs = loader_state.get("pending_outputs", {})
        if not isinstance(pending_outputs, dict):
            raise ResumeStateError("[InvalidResumeState] pending_outputs must be a dict")
        stages = state.get("stages")
        if not isinstance(stages, list):
            raise ResumeStateError("[InvalidResumeState] stages must be a list")
        if len(stages) != len(self.loader._stages):
            raise ResumeStateError("[InvalidResumeState] loader stage count does not match")

        worker_states: dict[str, dict[str, object]] = {}
        for worker_id, worker_state in workers.items():
            if not isinstance(worker_id, str) or not worker_id.isdigit():
                raise ResumeStateError("[InvalidResumeState] worker id must be a numeric string")
            numeric_worker_id = int(worker_id)
            if numeric_worker_id < 0 or numeric_worker_id >= self.loader._state_worker_count():
                raise ResumeStateError("[InvalidResumeState] worker id is out of range")
            if not isinstance(worker_state, dict):
                raise ResumeStateError("[InvalidResumeState] worker state must be a dict")
            if "identity" in worker_state:
                raise ResumeStateError("[InvalidResumeState] live state must not contain identity")
            worker_states[worker_id] = worker_state
        parsed_pending: dict[str, list[object]] = {}
        for worker_id, items in pending_outputs.items():
            if not isinstance(worker_id, str) or not worker_id.isdigit():
                raise ResumeStateError("[InvalidResumeState] pending worker id must be a numeric string")
            numeric_worker_id = int(worker_id)
            if numeric_worker_id < 0 or numeric_worker_id >= self.loader._state_worker_count():
                raise ResumeStateError("[InvalidResumeState] pending worker id is out of range")
            if not isinstance(items, list):
                raise ResumeStateError("[InvalidResumeState] pending_outputs entry must be a list")
            parsed_pending[worker_id] = items
        self.num_yielded = num_yielded
        return worker_states, next_worker, parsed_pending, stages

    def _stage_states(self) -> list[object]:
        stage_states: list[object] = []
        for index, (stage_factory, stage) in enumerate(zip(self.loader._stages, self.stages, strict=True)):
            if not isinstance(stage, Stateful):
                raise UnsupportedResume(
                    f"[UnsupportedResume] loader stage kind={getattr(stage_factory, 'kind', None)!r} index={index}"
                )
            stage_states.append(stage.state_dict())
        return stage_states

    def _load_stage_state(self, stages: list[object]) -> None:
        for stage_factory, stage, stage_state in zip(self.loader._stages, self.stages, stages, strict=True):
            if not isinstance(stage, Stateful):
                raise UnsupportedResume(f"[UnsupportedResume] loader stage kind={stage_factory.kind!r}")
            if not isinstance(stage_state, dict):
                raise ResumeStateError("[InvalidResumeState] loader stage state must be a dict")
            stage.load_state_dict(stage_state)
