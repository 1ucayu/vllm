# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Observe real scheduler calls around a failed remote-prefill admission."""

import json
import sys
from unittest.mock import patch

import pytest

from tests.config_utils import create_test_vllm_config
from tests.v1.kv_connector.unit.test_nixl_simple_cpu_offload import (
    NIXL_WRAPPER_PATCH,
    FakeNixlWrapper,
)
from tests.v1.kv_connector.unit.utils import (
    create_model_runner_output,
    create_request,
    create_scheduler,
)
from vllm.config import CacheConfig, KVTransferConfig
from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
    MultiConnector,
    MultiKVConnectorWorkerMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    OffloadingWorkerMetadata,
)
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_offload.cpu.shared_offload_region import SharedOffloadRegion
from vllm.v1.request import RequestStatus


def observe(scheduler, label):
    events = []

    def trace(frame, event, value):
        code = frame.f_code
        if event == "call":
            if code is MultiConnector.protect_pending_stores.__code__:
                events.append("protect")
            elif code is Scheduler._preempt_request.__code__:
                events.append("preempt " + frame.f_locals["request"].request_id)
        elif event == "return" and code is KVCacheManager.allocate_slots.__code__:
            req_id = frame.f_locals["request"].request_id
            events.append(("blocked " if value is None else "allocated ") + req_id)

    previous = sys.getprofile()
    sys.setprofile(trace)
    try:
        output = scheduler.schedule()
    finally:
        sys.setprofile(previous)
    offload, nixl = output.kv_connector_metadata.metadata
    row = dict(
        step=label,
        events=events,
        preempted=sorted(output.preempted_req_ids or ()),
        stores=sorted(offload.store_jobs),
        receives=sorted(nixl.reqs_to_recv),
        pushes=sorted(nixl.push_registrations or ()),
    )
    print("OBSERVE", json.dumps(row))
    return output, row


def reader(number, blocks):
    req = create_request(
        request_id=number, num_tokens=4 * blocks, block_size=4, max_tokens=1,
        do_remote_prefill=True, num_remote_blocks=blocks,
    )
    req.kv_transfer_params["transfer_id"] = f"transfer-{number}"
    req.priority = number - 4
    return req


@pytest.mark.cpu_test
@pytest.mark.parametrize("policy", ["fcfs", "priority"])
@pytest.mark.parametrize("async_scheduling", [False, True])
@pytest.mark.parametrize("connector", ["NixlConnector", "NixlPushConnector"])
@pytest.mark.parametrize("first_waiter", [False, True])
@patch(NIXL_WRAPPER_PATCH, FakeNixlWrapper)
def test_waiting_failure_and_running_preemption(
    policy, async_scheduling, connector, first_waiter
):
    """A writer needs block five one step after a remote reader fails to fit."""
    children = [
        {
            "kv_connector": "OffloadingConnector",
            "kv_role": "kv_both",
            "kv_connector_extra_config": {
                "cpu_bytes_to_use": 16 * SharedOffloadRegion.BLOCK_SIZE_ALIGNMENT,
                "store_trigger": "on_preemption",
            },
        },
        {"kv_connector": connector, "kv_role": "kv_consumer"},
    ]
    config = create_test_vllm_config(
        cache_config=CacheConfig(block_size=4),
        kv_transfer_config=KVTransferConfig(
            kv_connector="MultiConnector", kv_role="kv_both",
            kv_connector_extra_config={"connectors": children},
        ),
    )
    config.cache_config.kv_cache_layout = "LBNHC"
    config.scheduler_config.async_scheduling = async_scheduling
    config.scheduler_config.policy = policy
    scheduler = create_scheduler(config, num_blocks=7 if first_waiter else 5)
    print("CASE", json.dumps(dict(policy=policy, async_scheduling=async_scheduling,
                                  connector=connector, first_waiter=first_waiter)))
    try:
        writer = create_request(request_id=1, num_tokens=15, block_size=4, max_tokens=4)
        scheduler.add_request(writer)
        out, _ = observe(scheduler, "fill")
        scheduler.update_from_output(out, create_model_runner_output([writer]))

        # With two waiters, the small receive consumes the two extra blocks.
        if first_waiter:
            scheduler.add_request(reader(2, 2))
        large = reader(3, 4)
        scheduler.add_request(large)
        out, row = observe(scheduler, "shortfall")
        assert row["events"].count("protect") == (2 if first_waiter else 1)
        assert row["events"][-2:] == ["protect", "blocked id-3"]
        assert not row["preempted"] and writer.status == RequestStatus.RUNNING
        assert large.status == RequestStatus.WAITING
        assert row["receives"] == (["id-2"] if first_waiter else [])
        scheduler.update_from_output(out, create_model_runner_output([writer]))

        out, row = observe(scheduler, "spill")
        assert row["preempted"] == ["id-1"] and "protect" not in row["events"]
        assert "preempt id-1" in row["events"] and "id-3" not in row["receives"]
        (job,) = row["stores"]
        scheduler.update_from_output(out, create_model_runner_output([]))

        # The spill is still in flight. The real scheduler must recheck it.
        out, row = observe(scheduler, "pending")
        assert "protect" in row["events"] and "blocked id-3" in row["events"]
        assert "id-3" not in row["receives"] and "id-3" not in row["pushes"]
        ack = OffloadingWorkerMetadata(completed_jobs={job: 1})
        reports = MultiKVConnectorWorkerMetadata((ack, None))
        scheduler.update_from_output(
            out, create_model_runner_output([], kv_connector_worker_meta=reports)
        )
        scheduler.finish_requests(writer.request_id, RequestStatus.FINISHED_ABORTED)
        _, row = observe(scheduler, "ready")
        assert "allocated id-3" in row["events"] and "id-3" in row["receives"]
        if connector == "NixlPushConnector":
            assert "id-3" in row["pushes"]
    finally:
        scheduler.shutdown()
