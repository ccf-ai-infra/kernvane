# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Sequence

import pytest
import torch

from vllm.v1.worker.gpu import buffer_utils


class _DummyBuffer:
    """CPU-only stand-in for UvaBuffer/NonUvaBuffer so tests run without a GPU."""

    def __init__(self, size: int | Sequence[int], dtype: torch.dtype):
        self.cpu = torch.zeros(size, dtype=dtype, device="cpu")
        self.np = self.cpu.numpy()

    def uva(self, n: int | None = None) -> torch.Tensor:
        return self.cpu[:n] if n is not None else self.cpu


class _FakeCudaEvent:
    def __init__(self) -> None:
        self.recorded_stream: object | None = None
        self.completed = False

    def record(self, stream: object | None = None) -> None:
        self.recorded_stream = stream

    def query(self) -> bool:
        return self.completed


@pytest.fixture
def cpu_uva_pool(monkeypatch):
    monkeypatch.setattr(buffer_utils, "is_uva_available", lambda: True)
    monkeypatch.setattr(buffer_utils, "UvaBuffer", _DummyBuffer)
    orig_default = buffer_utils._DEFAULT_MAX_CONCURRENCY
    yield
    buffer_utils._DEFAULT_MAX_CONCURRENCY = orig_default


def test_default_max_concurrency_floor_is_four(cpu_uva_pool):
    assert buffer_utils._DEFAULT_MAX_CONCURRENCY >= 4

    buffer_utils.set_default_max_concurrency(1)
    assert buffer_utils._DEFAULT_MAX_CONCURRENCY == 4

    buffer_utils.set_default_max_concurrency(2)
    assert buffer_utils._DEFAULT_MAX_CONCURRENCY == 4

    pool = buffer_utils.UvaBufferPool(4, torch.int32)
    assert pool.max_concurrency == 4
    assert len(pool._uva_bufs) == 4

    # Higher concurrency values are preserved verbatim.
    buffer_utils.set_default_max_concurrency(6)
    assert buffer_utils._DEFAULT_MAX_CONCURRENCY == 6
    pool_wide = buffer_utils.UvaBufferPool(4, torch.int32)
    assert pool_wide.max_concurrency == 6

    # Explicit max_concurrency overrides remain honored (e.g. unit tests).
    pool_explicit = buffer_utils.UvaBufferPool(4, torch.int32, max_concurrency=2)
    assert pool_explicit.max_concurrency == 2
    assert len(pool_explicit._uva_bufs) == 2


def test_round_robin_preserves_step_t_during_step_t_plus_2(cpu_uva_pool):
    buffer_utils.set_default_max_concurrency(2)
    pool = buffer_utils.UvaBufferPool(4, torch.int32)

    views = [pool.copy_to_uva([step, step + 10]) for step in range(4)]
    # Step 2 (T+2) must not clobber Step 0 (T) because slot depth is >= 4.
    assert views[0].tolist() == [0, 10]
    assert views[1].tolist() == [1, 11]
    assert views[2].tolist() == [2, 12]
    assert views[3].tolist() == [3, 13]


def test_growth_defers_old_buffer_retirement_until_event_completes(
    cpu_uva_pool, monkeypatch
):
    created_events: list[_FakeCudaEvent] = []
    sentinel_stream = object()

    def make_event() -> _FakeCudaEvent:
        ev = _FakeCudaEvent()
        created_events.append(ev)
        return ev

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: sentinel_stream)
    monkeypatch.setattr(torch.cuda, "Event", make_event)

    pool = buffer_utils.UvaBufferPool(2, torch.int32, max_concurrency=2)
    # First call uses slot 1 (since _curr starts at 0).
    old_slot1 = pool._uva_bufs[1]
    res = pool.copy_to_uva([10, 20, 30])
    assert res.tolist() == [10, 20, 30]
    assert pool._uva_bufs[1] is not old_slot1
    assert pool._uva_bufs[1].cpu.shape == (4,)

    # Old buffer is retained with an event recorded on the active stream.
    assert len(created_events) == 1
    assert created_events[0].recorded_stream is sentinel_stream
    assert len(pool._retired_bufs) == 1
    assert pool._retired_bufs[0][1] is old_slot1

    # Subsequent copy while event is still pending keeps the retired buffer alive.
    pool.copy_to_uva([1, 2])
    assert len(pool._retired_bufs) == 1
    assert pool._retired_bufs[0][1] is old_slot1

    # Once the event completes, the next copy prunes the retired buffer.
    created_events[0].completed = True
    pool.copy_to_uva([3, 4])
    assert pool._retired_bufs == []


def test_growth_skips_event_record_during_stream_capture(cpu_uva_pool, monkeypatch):
    def fail_event():
        raise AssertionError("CUDA Event must not be created during stream capture")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(torch.cuda, "Event", fail_event)

    pool = buffer_utils.UvaBufferPool(2, torch.int32, max_concurrency=2)
    res = pool.copy_to_uva([1, 2, 3, 4, 5])
    assert res.tolist() == [1, 2, 3, 4, 5]
    assert pool._retired_bufs == []
