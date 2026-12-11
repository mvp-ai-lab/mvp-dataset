"""Tests for shm tensor detachment, bounded checkpoint buffers, and prefetch_factor identity."""

from __future__ import annotations

import copy
import dataclasses
import time
from collections import OrderedDict, UserDict, defaultdict, deque, namedtuple
from types import SimpleNamespace
from typing import NamedTuple

import pytest
import torch
from torch.utils.data import get_worker_info

from mvp_dataset import Dataset, RuntimeContext, TorchLoader
from mvp_dataset.core.resume import ResumeStateError
from mvp_dataset.loader._worker import _WorkerItem, _WorkerState
from mvp_dataset.loader.iterator import _ResumeMergeIterator, detach_shm_tensors

from .helpers import build_records, write_jsonl_file
from .test_loader_checkpoint import _shutdown


class _NamedPair(NamedTuple):
    tokens: torch.Tensor
    label: str


_LegacyPair = namedtuple("_LegacyPair", ["tokens", "meta"])


@dataclasses.dataclass
class _MutableSample:
    tokens: torch.Tensor
    meta: str


@dataclasses.dataclass(frozen=True, slots=True)
class _FrozenSlottedSample:
    tokens: torch.Tensor
    meta: tuple[int, ...]


class _CustomBox:
    def __init__(self, tokens: torch.Tensor, tag: str) -> None:
        self.tokens = tokens
        self.tag = tag


class _TensorSequenceDataset:
    """Deterministic multi-worker dataset emitting CPU tensors for shm/buffer tests."""

    def __init__(self, count: int = 24, *, uneven: bool = False) -> None:
        self.count = count
        self.uneven = uneven
        self.pending_state: dict[str, int] | None = None

    def identity(self) -> dict[str, object]:
        return {"tensor_seq": 1, "count": self.count, "uneven": self.uneven}

    def load_live_state(self, state: dict[str, int]) -> None:
        self.pending_state = dict(state)

    def __iter__(self) -> _TensorSequenceIterator:
        state = self.pending_state
        self.pending_state = None
        return _TensorSequenceIterator(self.count, self.uneven, state)


class _TensorSequenceIterator:
    def __init__(self, count: int, uneven: bool, state: dict[str, int] | None) -> None:
        info = get_worker_info()
        self.worker = 0 if info is None else int(info.id)
        self.limit = count - self.worker if uneven else count
        self.position = 0 if state is None else int(state["position"])

    def __iter__(self) -> _TensorSequenceIterator:
        return self

    def __next__(self) -> dict[str, object]:
        if self.position >= self.limit:
            raise StopIteration
        pos = self.position
        self.position += 1
        base = self.worker * 1000 + pos
        return {
            "worker": self.worker,
            "pos": pos,
            "input_ids": torch.arange(base, base + 8, dtype=torch.int64),
            "pixel_values": torch.full((2, 3), float(base), dtype=torch.bfloat16),
            "nested": (
                torch.tensor([base, base + 1], dtype=torch.int32),
                {"mask": torch.tensor([True, False, True], dtype=torch.bool)},
            ),
        }

    def live_state(self) -> dict[str, int]:
        return {"position": self.position}


def _collect_tensors(value: object, *, seen: set[int] | None = None) -> list[torch.Tensor]:
    if seen is None:
        seen = set()
    if isinstance(value, torch.Tensor):
        return [value]
    obj_id = id(value)
    if obj_id in seen:
        return []
    seen.add(obj_id)
    found: list[torch.Tensor] = []
    if isinstance(value, dict):
        for item in value.values():
            found.extend(_collect_tensors(item, seen=seen))
    elif isinstance(value, (list, tuple, deque)):
        for item in value:
            found.extend(_collect_tensors(item, seen=seen))
    elif dataclasses.is_dataclass(value) and not isinstance(value, type):
        for field in dataclasses.fields(value):
            if hasattr(value, field.name):
                found.extend(_collect_tensors(getattr(value, field.name), seen=seen))
    elif hasattr(value, "__dict__") and not isinstance(value, type):
        for item in value.__dict__.values():
            found.extend(_collect_tensors(item, seen=seen))
    return found


def _assert_no_shared_cpu_tensors(value: object) -> list[torch.Tensor]:
    tensors = _collect_tensors(value)
    for tensor in tensors:
        if tensor.device.type == "cpu":
            assert not tensor.untyped_storage().is_shared()
            assert not tensor.is_shared()
    return tensors


def _sample_key(item: dict[str, object]) -> tuple[int, int, list[int], list[float], list[int], list[bool]]:
    nested_tensor, nested_dict = item["nested"]
    return (
        int(item["worker"]),
        int(item["pos"]),
        item["input_ids"].tolist(),
        item["pixel_values"].float().tolist(),
        nested_tensor.tolist(),
        nested_dict["mask"].tolist(),
    )


def _expected_tensor_sequence(count: int, num_workers: int, *, uneven: bool = False) -> list[tuple[object, ...]]:
    worker_count = max(1, num_workers)
    out: list[tuple[object, ...]] = []
    for pos in range(count):
        for worker in range(worker_count):
            limit = count - worker if uneven else count
            if pos >= limit:
                continue
            base = worker * 1000 + pos
            out.append(
                (
                    worker,
                    pos,
                    list(range(base, base + 8)),
                    torch.full((2, 3), float(base), dtype=torch.bfloat16).float().tolist(),
                    [base, base + 1],
                    [True, False, True],
                )
            )
    return out


def test_detach_shm_tensors_containers_dtypes_and_cycles() -> None:
    t_int = torch.arange(12, dtype=torch.int64).view(3, 4).share_memory_()[:, ::2]
    t_bf16 = torch.linspace(0, 1, 6, dtype=torch.bfloat16).share_memory_()
    t_grad = torch.tensor([1.5, -2.5], dtype=torch.float32, requires_grad=True).share_memory_()
    t_empty = torch.empty(0, dtype=torch.uint8).share_memory_()
    t_private = torch.tensor([7, 8, 9], dtype=torch.int32)
    assert t_int.untyped_storage().is_shared()
    assert t_bf16.untyped_storage().is_shared()
    assert t_grad.untyped_storage().is_shared()
    assert not t_private.untyped_storage().is_shared()

    dd: defaultdict[str, object] = defaultdict(list)
    dd["a"] = t_bf16
    od = OrderedDict([("first", t_int), ("second", "keep")])
    ud = UserDict({"u": t_int})
    cyclic_list: list[object] = [t_int]
    cyclic_list.append(cyclic_list)
    cyclic_obj = _CustomBox(t_bf16, "cyclic")
    cyclic_obj.self_ref = cyclic_obj

    untouched_meta = _CustomBox(t_private, "untouched")
    payload = {
        "slice": t_int,
        "shared_ref_dup": t_int,
        "bf16": t_bf16,
        "grad": t_grad,
        "empty": t_empty,
        "private": t_private,
        "ordered": od,
        "default": dd,
        "userdict": ud,
        "tuple": (t_int, "x"),
        "named": _NamedPair(tokens=t_bf16, label="lbl"),
        "legacy_named": _LegacyPair(tokens=t_int, meta=42),
        "mutable_dc": _MutableSample(tokens=t_bf16, meta="m"),
        "frozen_dc": _FrozenSlottedSample(tokens=t_int, meta=(1, 2)),
        "custom": _CustomBox(t_bf16, "box"),
        "namespace": SimpleNamespace(t=t_int, keep=123),
        "deque": deque([t_bf16], maxlen=4),
        "cyclic_list": cyclic_list,
        "cyclic_obj": cyclic_obj,
        "untouched": untouched_meta,
    }

    detached = detach_shm_tensors(payload)
    assert isinstance(detached, dict)
    tensors = _assert_no_shared_cpu_tensors(detached)
    assert len(tensors) >= 12

    assert torch.equal(detached["slice"], t_int)
    assert detached["slice"].dtype == t_int.dtype
    assert detached["slice"].shape == t_int.shape
    assert detached["slice"] is detached["shared_ref_dup"]
    assert torch.equal(detached["bf16"], t_bf16)
    assert detached["bf16"].dtype == torch.bfloat16
    assert torch.equal(detached["grad"], t_grad)
    assert detached["grad"].requires_grad is True
    assert detached["empty"].shape == (0,)
    assert detached["empty"].dtype == torch.uint8
    assert detached["private"] is t_private
    assert detached["untouched"] is untouched_meta

    assert isinstance(detached["ordered"], OrderedDict)
    assert list(detached["ordered"].keys()) == ["first", "second"]
    assert isinstance(detached["default"], defaultdict)
    assert detached["default"].default_factory is list
    assert isinstance(detached["userdict"], UserDict)
    assert isinstance(detached["named"], _NamedPair)
    assert isinstance(detached["legacy_named"], _LegacyPair)
    assert isinstance(detached["mutable_dc"], _MutableSample)
    assert isinstance(detached["frozen_dc"], _FrozenSlottedSample)
    assert isinstance(detached["custom"], _CustomBox)
    assert isinstance(detached["deque"], deque) and detached["deque"].maxlen == 4

    assert detached["cyclic_list"][1] is detached["cyclic_list"]
    assert detached["cyclic_list"] is not cyclic_list
    assert detached["cyclic_obj"].self_ref is detached["cyclic_obj"]
    assert detached["cyclic_obj"] is not cyclic_obj


def test_resume_merge_iterator_detaches_shm_tensors_on_next_and_state_dict() -> None:
    t0 = torch.tensor([1, 2, 3], dtype=torch.int64).share_memory_()
    t1 = torch.tensor([4, 5, 6], dtype=torch.int64).share_memory_()
    t2 = torch.tensor([7, 8, 9], dtype=torch.int64).share_memory_()

    stream = iter(
        [
            _WorkerItem(0, {"x": t0}),
            _WorkerItem(1, {"x": t1}),
            _WorkerItem(0, {"x": t2}),
            _WorkerState(0, {"pos": 2}, 1),
            _WorkerState(1, {"pos": 1}, 1),
        ]
    )
    merge = _ResumeMergeIterator(
        stream,
        num_workers=2,
        next_worker=0,
        pending_outputs={},
        snapshot_request=SimpleNamespace(value=0),
    )

    first = next(merge)
    assert torch.equal(first["x"], t0)
    assert not first["x"].untyped_storage().is_shared()

    state = merge.state_dict()
    assert len(_assert_no_shared_cpu_tensors(merge.buffers)) == 2
    assert len(_assert_no_shared_cpu_tensors(state["pending_outputs"])) == 2
    assert torch.equal(state["pending_outputs"]["1"][0]["x"], t1)
    assert torch.equal(state["pending_outputs"]["0"][0]["x"], t2)


@pytest.mark.parametrize("num_workers", [1, 2])
@pytest.mark.parametrize("prefetch_factor", [1, 2])
@pytest.mark.parametrize("steps_between_saves", [0, 1])
def test_torch_loader_repeated_state_dict_bounded_and_shm_detached(
    num_workers: int,
    prefetch_factor: int,
    steps_between_saves: int,
) -> None:
    count = 16

    def build() -> TorchLoader:
        return TorchLoader(
            _TensorSequenceDataset(count=count),
            num_workers=num_workers,
            prefetch_factor=prefetch_factor,
            multiprocessing_context="spawn",
            pin_memory=False,
            timeout=30,
        )

    expected = _expected_tensor_sequence(count, num_workers)
    loader = build()
    iterator = iter(loader)
    checkpoints: list[tuple[int, dict[str, object]]] = []
    consumed: list[tuple[object, ...]] = []
    prev_lengths: dict[str, int] | None = None
    try:
        consumed.append(_sample_key(next(iterator)))
        for save_idx in range(3):
            if save_idx > 0:
                for _ in range(steps_between_saves):
                    consumed.append(_sample_key(next(iterator)))
            # Let workers finish processing any queued tasks before snapshotting.
            time.sleep(0.05)
            state = loader.state_dict()
            checkpoints.append((len(consumed), copy.deepcopy(state)))

            # Verify zero shared-memory CPU tensors in live buffers and checkpoint payload.
            _assert_no_shared_cpu_tensors(iterator.merge_stream.buffers)
            pending = state["state"]["loader"]["pending_outputs"]
            _assert_no_shared_cpu_tensors(pending)

            current_lengths = {str(w): len(pending.get(str(w), [])) for w in range(num_workers)}
            for worker_key, length in current_lengths.items():
                assert length <= prefetch_factor, (
                    f"worker {worker_key} pending_outputs={length} exceeded prefetch_factor={prefetch_factor} "
                    f"at save {save_idx}"
                )
            if steps_between_saves == 0 and prev_lengths is not None:
                for worker_key, length in current_lengths.items():
                    assert length <= prev_lengths[worker_key], (
                        f"worker {worker_key} pending_outputs grew with 0 next() calls: "
                        f"{prev_lengths[worker_key]} -> {length}"
                    )
            prev_lengths = current_lengths

        consumed.extend(_sample_key(item) for item in iterator)
    finally:
        _shutdown(iterator)

    assert consumed == expected

    for offset, state in checkpoints:
        restored = build()
        restored.load_state_dict(state)
        restored_iter = iter(restored)
        try:
            resumed_items = [_sample_key(item) for item in restored_iter]
        finally:
            _shutdown(restored_iter)
        assert resumed_items == expected[offset:]


def test_torch_loader_resume_from_legacy_oversized_pending_outputs_does_not_grow() -> None:
    count = 12
    expected = _expected_tensor_sequence(count, num_workers=1)

    # Create a baseline checkpoint at prefetch_factor=4 so pending_outputs["0"] has 4 items.
    loader_pf4 = TorchLoader(
        _TensorSequenceDataset(count=count),
        num_workers=1,
        prefetch_factor=4,
        multiprocessing_context="spawn",
        timeout=30,
    )
    iter_pf4 = iter(loader_pf4)
    try:
        first = _sample_key(next(iter_pf4))
        time.sleep(0.1)
        legacy_state = loader_pf4.state_dict()
        assert first == expected[0]
    finally:
        _shutdown(iter_pf4)

    initial_pending = len(legacy_state["state"]["loader"]["pending_outputs"].get("0", []))
    assert initial_pending >= 2

    # Inject legacy prefetch_factor field to mimic iter_1500 production checkpoints.
    legacy_state["identity"]["loader"]["prefetch_factor"] = 4
    legacy_snapshot = copy.deepcopy(legacy_state)

    # Resume with prefetch_factor=1: must load cleanly, not mutate caller dict, and not grow buffer.
    loader_pf1 = TorchLoader(
        _TensorSequenceDataset(count=count),
        num_workers=1,
        prefetch_factor=1,
        multiprocessing_context="spawn",
        timeout=30,
    )
    loader_pf1.load_state_dict(legacy_state)
    assert legacy_state["identity"]["loader"]["prefetch_factor"] == 4
    assert legacy_state["identity"] == legacy_snapshot["identity"]

    iter_pf1 = iter(loader_pf1)
    try:
        time.sleep(0.05)
        resaved = loader_pf1.state_dict()
        assert len(resaved["state"]["loader"]["pending_outputs"].get("0", [])) == initial_pending
        resumed = [_sample_key(item) for item in iter_pf1]
    finally:
        _shutdown(iter_pf1)

    assert resumed == expected[1:]


def test_torch_loader_zero_workers_and_uneven_four_workers_bounded() -> None:
    count = 10
    for num_workers, prefetch_factor in [(0, 1), (0, 2), (4, 1), (4, 2)]:
        expected = _expected_tensor_sequence(count, num_workers, uneven=True)

        def build(nw: int = num_workers, pf: int = prefetch_factor) -> TorchLoader:
            return TorchLoader(
                _TensorSequenceDataset(count=count, uneven=True),
                num_workers=nw,
                prefetch_factor=pf,
                multiprocessing_context="spawn" if nw > 0 else None,
                timeout=30 if nw > 0 else 0,
            )

        loader = build()
        iterator = iter(loader)
        consumed: list[tuple[object, ...]] = []
        saved: list[tuple[int, dict[str, object]]] = []
        try:
            for save_idx in range(3):
                if save_idx > 0:
                    consumed.append(_sample_key(next(iterator)))
                state = loader.state_dict()
                saved.append((len(consumed), copy.deepcopy(state)))
                pending = state["state"]["loader"]["pending_outputs"]
                _assert_no_shared_cpu_tensors(pending)
                for w in range(max(1, num_workers)):
                    assert len(pending.get(str(w), [])) <= prefetch_factor
            consumed.extend(_sample_key(item) for item in iterator)
        finally:
            _shutdown(iterator)

        assert consumed == expected
        for offset, state in saved:
            restored = build()
            restored.load_state_dict(state)
            restored_iter = iter(restored)
            try:
                assert [_sample_key(item) for item in restored_iter] == expected[offset:]
            finally:
                _shutdown(restored_iter)


def test_prefetch_factor_excluded_from_identity_and_legacy_compatible(tmp_path) -> None:
    records = build_records(count=12)
    path = write_jsonl_file(tmp_path, records)

    def make_dataset(*, rank: int = 0, world_size: int = 1, seed: int = 11) -> Dataset:
        ctx = RuntimeContext(rank=rank, world_size=world_size, epoch=0, seed=seed)
        return Dataset.from_source("jsonl", shards=path, context=ctx)

    loader_pf1 = TorchLoader(make_dataset(), num_workers=1, prefetch_factor=1, multiprocessing_context="spawn")
    loader_pf2 = TorchLoader(make_dataset(), num_workers=1, prefetch_factor=2, multiprocessing_context="spawn")
    loader_pf4 = TorchLoader(make_dataset(), num_workers=1, prefetch_factor=4, multiprocessing_context="spawn")

    id_pf1 = loader_pf1.identity()
    id_pf2 = loader_pf2.identity()
    id_pf4 = loader_pf4.identity()
    assert "prefetch_factor" not in id_pf1["loader"]
    assert id_pf1 == id_pf2 == id_pf4

    # Save a checkpoint with pf=2, add legacy "prefetch_factor": 2, and restore into pf=1 and pf=4.
    iter_pf2 = iter(loader_pf2)
    try:
        consumed = [next(iter_pf2) for _ in range(4)]
        state = loader_pf2.state_dict()
        remaining = list(iter_pf2)
    finally:
        _shutdown(iter_pf2)

    assert "prefetch_factor" not in state["identity"]["loader"]

    legacy_state = copy.deepcopy(state)
    legacy_state["identity"]["loader"]["prefetch_factor"] = 2

    for pf in (1, 2, 4):
        target = TorchLoader(make_dataset(), num_workers=1, prefetch_factor=pf, multiprocessing_context="spawn")
        target.load_state_dict(legacy_state)
        assert legacy_state["identity"]["loader"]["prefetch_factor"] == 2
        target_iter = iter(target)
        try:
            assert list(target_iter) == remaining
        finally:
            _shutdown(target_iter)

    # Also verify live _TorchLoaderIterator.load_state_dict accepts legacy identity without mutation.
    live_loader = TorchLoader(make_dataset(), num_workers=0, prefetch_factor=1)
    live_iter = iter(live_loader)
    live_state = live_loader.state_dict()
    live_legacy = copy.deepcopy(live_state)
    live_legacy["identity"]["loader"]["prefetch_factor"] = 2
    live_iter.load_state_dict(live_legacy)
    assert live_legacy["identity"]["loader"]["prefetch_factor"] == 2

    # True mismatches must still fail with ResumeStateError (ValueError subclass).
    mismatch_cases = [
        TorchLoader(make_dataset(), num_workers=2, prefetch_factor=1, multiprocessing_context="spawn"),
        TorchLoader(
            make_dataset(rank=1, world_size=2),
            num_workers=1,
            prefetch_factor=1,
            multiprocessing_context="spawn",
        ),
        TorchLoader(
            make_dataset(rank=0, world_size=2),
            num_workers=1,
            prefetch_factor=1,
            multiprocessing_context="spawn",
        ),
        TorchLoader(make_dataset(seed=99), num_workers=1, prefetch_factor=1, multiprocessing_context="spawn"),
        TorchLoader(make_dataset(), num_workers=1, batch_size=2, prefetch_factor=1, multiprocessing_context="spawn"),
    ]
    for wrong_loader in mismatch_cases:
        with pytest.raises(ResumeStateError, match=r"\[ResumeIdentityMismatch\]"):
            wrong_loader.load_state_dict(legacy_state)
    assert len(consumed) + len(remaining) == len(records)
