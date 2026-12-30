"""Trace allocations without altering scheduler or allocator methods."""

import json
import sys

import pytest

from tests.v1.kv_connector.unit.offloading_connector.test_scheduler import (
    _nixl_offload_config,
    test_store_hold_does_not_inflate_parked_swa_reservation as run_parked_case,
    test_read_only_preemption_does_not_block_nixl as run_read_only_case,
)
from tests.v1.kv_connector.unit.test_nixl_simple_cpu_offload import (
    NIXL_WRAPPER_PATCH,
    FakeNixlWrapper,
)
from tests.v1.kv_connector.unit.utils import create_scheduler, make_kv_cache_config
from unittest.mock import patch
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.kv_cache_manager import KVCacheBlocks


@pytest.mark.parametrize("case", [run_read_only_case, run_parked_case])
def test_trace(case):
    def trace(frame, event, value):
        if event != "return" or frame.f_code is not Scheduler.schedule.__code__:
            return
        sched = frame.f_locals["self"]
        manager = sched.kv_cache_manager
        data = {
            "case": case.__name__, "step": sched.current_step,
            "free_blocks": manager.get_num_free_blocks(),
            "statuses": {key: req.status.name for key, req in sched.requests.items()},
            "reservations": {
                req.request_id: {
                    "cached": count,
                    "fresh": manager.get_request_remaining_blocks(req),
                    "blocks": manager.get_block_ids(req.request_id),
                }
                for req, count in sched._parked_reservations.items()
            },
        }
        print("OBSERVATION", json.dumps(data))
    old = sys.getprofile()
    sys.setprofile(trace)
    try:
        case()
    finally:
        sys.setprofile(old)


@patch(NIXL_WRAPPER_PATCH, FakeNixlWrapper)
def test_nested_holds():
    config = _nixl_offload_config("NixlConnector", 1, "on_compute", cpu_chunks=16)
    config.scheduler_config.async_scheduling = False
    cache = make_kv_cache_config(4, swa_enabled=True, sw_size=8, num_blocks=32)
    scheduler = create_scheduler(config, num_blocks=32, kv_cache_config=cache)
    manager = scheduler.kv_cache_manager
    pool = manager.block_pool
    available = manager.get_num_free_blocks()
    try:
        block = pool.blocks[7]
        hits = KVCacheBlocks(([], [block]))
        assert manager.num_recyclable_hit_blocks(hits) == 0
        with pytest.raises(RuntimeError, match="end early"):
            with manager.hold_block_ids_for_step([0, 7]):
                assert manager.get_num_free_blocks() == available - 1
                assert manager.num_recyclable_hit_blocks(hits) == 0
                with manager.hold_block_ids_for_step([7]):
                    assert manager.get_block_ref_count(7) == 2
                    manager.touch_block_ids([7])
                    assert manager.num_recyclable_hit_blocks(hits) == 1
                    manager.touch_block_ids([7])
                    assert manager.num_recyclable_hit_blocks(hits) == 0
                    manager.free_block_ids([7])
                    assert manager.num_recyclable_hit_blocks(hits) == 1
                assert manager.get_block_ref_count(7) == 2
                assert manager.num_recyclable_hit_blocks(hits) == 1
                raise RuntimeError("end early")
        assert manager.get_block_ref_count(7) == 1
        assert manager.num_recyclable_hit_blocks(hits) == 1
        manager.free_block_ids([7])
        assert manager.get_num_free_blocks() == available
        assert manager.get_block_ref_count(0) == manager.get_block_ref_count(7) == 0
    finally:
        scheduler.shutdown()
