# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A real scheduler with HiSparse host/indexer groups and simulated transfers."""

import json
from unittest.mock import patch

import pytest
import torch

from tests.config_utils import create_test_vllm_config
from tests.v1.kv_connector.unit.test_multi_connector import RangeTransport
from tests.v1.kv_connector.unit.test_nixl_simple_cpu_offload import (
    NIXL_WRAPPER_PATCH,
    FakeNixlWrapper,
)
from tests.v1.kv_connector.unit.utils import (
    create_model_runner_output,
    create_request,
    create_scheduler,
    make_kv_cache_group,
)
from vllm.config import CacheConfig, KVTransferConfig
from vllm.v1.core.single_type_kv_cache_manager import HiSparseHostManager
from vllm.v1.hisparse.coordinator import get_hisparse_coordinator
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheGroupRole
from vllm.v1.kv_offload.cpu.shared_offload_region import SharedOffloadRegion
from vllm.v1.request import RequestStatus


@pytest.mark.cpu_test
@pytest.mark.parametrize("mode", ["restart", "spill", "abort"])
@pytest.mark.parametrize("transport", ["NixlConnector", "NixlPushConnector"])
@patch(NIXL_WRAPPER_PATCH, FakeNixlWrapper)
def test_deferred_receive_and_pending_spill(transport, mode):
    # First a synchronous load for request 1, then an unrelated local decode.
    config = create_test_vllm_config(
        cache_config=CacheConfig(block_size=4),
        kv_transfer_config=KVTransferConfig(
            kv_connector="MultiConnector",
            kv_role="kv_both",
            kv_load_failure_policy="recompute",
            kv_connector_extra_config={
                "connectors": [
                    {
                        "kv_connector": RangeTransport.__name__,
                        "kv_role": "kv_consumer",
                        "kv_connector_extra_config": {
                            "lookup_responses": [4, 0, 0, 0],
                            "async": False,
                            "unordered": False,
                            "groups": [0, 1],
                        },
                    },
                    {"kv_connector": transport, "kv_role": "kv_consumer"},
                    {
                        "kv_connector": "OffloadingConnector",
                        "kv_role": "kv_both",
                        "kv_connector_extra_config": {
                            "store_trigger": "on_preemption",
                            "cpu_bytes_to_use": 16
                            * SharedOffloadRegion.BLOCK_SIZE_ALIGNMENT,
                        },
                    },
                ]
            },
        ),
    )
    config.cache_config.kv_cache_layout = "LBNHC"
    config.scheduler_config.policy = "priority"
    config.scheduler_config.async_scheduling = True
    spec = AttentionSpec(block_size=4, num_kv_heads=1, head_size=1, dtype=torch.float32)
    cache = KVCacheConfig(
        num_blocks=6,
        kv_cache_tensors=[],
        kv_cache_groups=[
            make_kv_cache_group(
                ["host"],
                spec,
                manager_config=HiSparseHostManager.config(),
                host_resident=True,
            ),
            make_kv_cache_group(
                ["indexer"],
                spec,
                role=KVCacheGroupRole.HISPARSE_INDEXER,
            ),
        ],
        hisparse_host_num_blocks=16,
    )
    scheduler = create_scheduler(
        config, num_blocks=6, kv_cache_config=cache, hash_block_size=4
    )
    try:
        manager = scheduler.kv_cache_manager
        get_hisparse_coordinator(manager)
        assert scheduler.defer_block_free and scheduler.defer_async_loads
        writer = create_request(request_id=1, num_tokens=16, block_size=4, max_tokens=1)
        other = create_request(request_id=2, num_tokens=1, block_size=4, max_tokens=6)
        scheduler.add_request(writer)
        scheduler.add_request(other)
        fill = scheduler.schedule()
        assert fill.has_sync_kv_loads, fill.num_scheduled_tokens
        sources = sorted(manager.get_block_ids(writer.request_id)[1])
        assert len(sources) == 4
        ahead = scheduler.schedule()
        assert set(ahead.num_scheduled_tokens) == {other.request_id}, (
            ahead.num_scheduled_tokens
        )

        # The failed synchronous load triggers preemption through update_from_output.
        scheduler.update_from_output(
            fill,
            create_model_runner_output(
                [writer, other], failed_sync_recving={writer.request_id}
            ),
        )
        assert writer.status == RequestStatus.PREEMPTED
        assert scheduler.sched_step_seq > scheduler.processed_step_seq
        if mode == "abort":
            scheduler.finish_requests(writer.request_id, RequestStatus.FINISHED_ABORTED)

        reader = create_request(
            request_id=3,
            num_tokens=16,
            block_size=4,
            do_remote_prefill=True,
            num_remote_blocks=4,
        )
        reader.priority = -2
        reader.kv_transfer_params["transfer_id"] = "remote-3"
        scheduler.add_request(reader)
        if mode == "spill":
            blocked = create_request(request_id=4, num_tokens=16, block_size=4)
            blocked.priority = -1
            scheduler.add_request(blocked)
        spill = scheduler.schedule()
        assert writer.request_id in spill.preempted_req_ids
        offload = spill.kv_connector_metadata.metadata[2]
        spill_sources = sorted(
            int(bid)
            for job in offload.store_jobs.values()
            for bid in job.src_spec.block_ids
        )
        targets = sorted(manager.get_block_ids(reader.request_id)[1])
        deferred = reader.request_id in scheduler.deferred_loads
        print(
            "RESULT",
            json.dumps(
                dict(
                    transport=transport,
                    mode=mode,
                    state=writer.status.name,
                    scheduled=scheduler.sched_step_seq,
                    processed=scheduler.processed_step_seq,
                    original=sources,
                    spill=spill_sources,
                    deferred=deferred,
                    destination=targets,
                    reader_status=reader.status.name,
                )
            ),
        )
        if mode == "restart":
            assert not spill_sources and not offload.store_jobs
        else:
            assert spill_sources == sources
        assert deferred and targets == sources
        assert reader.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        assert (
            reader.request_id
            not in spill.kv_connector_metadata.metadata[1].reqs_to_recv
        )
        scheduler.update_from_output(ahead, create_model_runner_output([other]))
        dispatch = scheduler.schedule()
        nixl = dispatch.kv_connector_metadata.metadata[1]
        host = dispatch.kv_connector_metadata.metadata[2]
        waits = getattr(host, "jobs_to_wait", None) or set()
        print(
            "DISPATCH",
            json.dumps(
                dict(
                    transport=transport,
                    mode=mode,
                    wait=sorted(waits),
                    spill=sorted(offload.store_jobs),
                    recv=reader.request_id in nixl.reqs_to_recv,
                )
            ),
        )
        assert reader.request_id in nixl.reqs_to_recv
        assert waits == set(offload.store_jobs)
        assert waits <= (host.jobs_to_flush or set())
    finally:
        scheduler.shutdown()
