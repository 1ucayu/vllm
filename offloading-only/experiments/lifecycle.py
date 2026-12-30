# SPDX-License-Identifier: Apache-2.0
"""Allocation and peer-wait probes through the actual vLLM scheduler."""

from __future__ import annotations

import json
from typing import Any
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
from vllm.config import CacheConfig, KVTransferConfig, VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
    MultiKVConnectorMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    OffloadingConnectorMetadata,
)
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_offload.cpu.shared_offload_region import SharedOffloadRegion
from vllm.v1.request import Request, RequestStatus


def _nixl_offload_config(
    connector: str,
    offload_idx: int,
    trigger: str,
    cpu_chunks: int,
    **offload_options: object,
) -> VllmConfig:
    children: list[dict[str, Any]] = [
        {"kv_connector": connector, "kv_role": "kv_consumer"}
    ]
    children.insert(
        offload_idx,
        {
            "kv_connector": "OffloadingConnector",
            "kv_role": "kv_both",
            "kv_connector_extra_config": {
                "cpu_bytes_to_use": cpu_chunks
                * SharedOffloadRegion.BLOCK_SIZE_ALIGNMENT,
                "store_trigger": trigger,
                **offload_options,
            },
        },
    )
    config = create_test_vllm_config(
        cache_config=CacheConfig(block_size=4),
        kv_transfer_config=KVTransferConfig(
            kv_connector="MultiConnector",
            kv_role="kv_both",
            kv_connector_extra_config={"connectors": children},
        ),
    )
    config.cache_config.kv_cache_layout = "LBNHC"
    return config


def _offload_meta(
    output: SchedulerOutput, offload_idx: int = 1
) -> OffloadingConnectorMetadata:
    meta = output.kv_connector_metadata
    assert isinstance(meta, MultiKVConnectorMetadata)
    offload = meta.metadata[offload_idx]
    assert isinstance(offload, OffloadingConnectorMetadata)
    return offload


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "trigger,release",
    [
        ("on_compute", "finish"),
        ("on_compute", "reset"),
        ("on_compute", "preempt"),
        ("on_compute", "resume"),
        ("on_preemption", "preempt"),
        ("on_preemption", "reset_spill"),
        ("on_preemption", "restart"),
        ("on_preemption", "abort_spill"),
    ],
)
@pytest.mark.parametrize(
    "connector,offload_idx", [("NixlConnector", 1), ("NixlPushConnector", 0)]
)
@patch(NIXL_WRAPPER_PATCH, FakeNixlWrapper)
def test_nixl_cannot_overwrite_a_pending_store(
    trigger, release, connector, offload_idx
):
    """A NIXL receive can write before the compute stream reaches its wait."""
    config = _nixl_offload_config(connector, offload_idx, trigger, cpu_chunks=16)
    config.scheduler_config.async_scheduling = False
    config.parallel_config.tensor_parallel_size = 2
    config.parallel_config.world_size = 2
    pending_spill = release in ("reset_spill", "abort_spill", "restart")
    if pending_spill:
        config.scheduler_config.policy = "priority"
    # On resume the writer needs five fresh blocks, leaving only its four
    # old store sources available for the receive.
    resume = release == "resume"
    scheduler = create_scheduler(config, num_blocks=10 if resume else 5)
    try:
        preempt = release not in ("finish", "reset")
        writer = create_request(
            request_id=1, num_tokens=16, block_size=4, max_tokens=4 if preempt else 1
        )
        if resume:
            # Skipping external reads lets the writer restart before the ack.
            writer.prefix_cache_hit_limit = 0
        scheduler.add_request(writer)
        jobs: set[int] = set()
        sources = {}

        def step(running: list[Request]) -> None:
            output = scheduler.schedule()
            stores = _offload_meta(output, offload_idx).store_jobs
            jobs.update(stores)
            sources.update(
                {
                    jid: [int(b) for b in job.src_spec.block_ids]
                    for jid, job in stores.items()
                }
            )
            scheduler.update_from_output(output, create_model_runner_output(running))

        step([writer])
        if release == "preempt":
            step([])
        elif resume or pending_spill:
            assert scheduler.reset_prefix_cache(reset_running_requests=True)
        assert writer.status == (
            RequestStatus.PREEMPTED if preempt else RequestStatus.FINISHED_LENGTH_CAPPED
        )
        if release == "reset":
            assert scheduler.reset_connector_cache()
        elif release == "abort_spill":
            scheduler.finish_requests(writer.request_id, RequestStatus.FINISHED_ABORTED)

        reader = create_request(
            request_id=2,
            num_tokens=16,
            block_size=4,
            do_remote_prefill=True,
            num_remote_blocks=4,
        )
        assert reader.kv_transfer_params is not None
        reader.kv_transfer_params["transfer_id"] = "remote-prefill"
        if pending_spill:
            reader.priority = -2
        scheduler.add_request(reader)
        if release == "reset_spill":
            # A second allocation reaches the full pool before the old writer
            # can restart. That keeps its pending spill alive.
            blocked = create_request(request_id=3, num_tokens=16, block_size=4)
            blocked.priority = -1
            scheduler.add_request(blocked)
        output = scheduler.schedule()
        meta = output.kv_connector_metadata.metadata
        off = meta[offload_idx]
        nx = meta[1 - offload_idx]
        previous = sorted(jobs)
        jobs.update(off.store_jobs)
        assert reader.request_id in nx.reqs_to_recv
        if resume:
            assert writer.status is RequestStatus.RUNNING
        if connector == "NixlPushConnector":
            assert reader.request_id in nx.push_registrations
        recv = nx.reqs_to_recv[reader.request_id]
        targets = set(recv.local_block_ids[0])
        conflicts = {jid for jid, blocks in sources.items() if targets & set(blocks)}
        for jid, job in off.store_jobs.items():
            if job.req_id == writer.request_id:
                sources[jid] = [int(b) for b in job.src_spec.block_ids]
                if targets & set(sources[jid]):
                    conflicts.add(jid)
        waits = getattr(off, "jobs_to_wait", None) or set()
        print(
            "PROBE",
            json.dumps(
                dict(
                    transport=connector,
                    trigger=trigger,
                    release=release,
                    previous=previous,
                    targets=sorted(targets),
                    sources=sources,
                    flush=sorted(off.jobs_to_flush or []),
                    wait=sorted(waits),
                    conflicts=sorted(conflicts),
                )
            ),
        )
        assert targets
        if release in ("restart", "abort_spill"):
            # A new lookup clears the previous spill. An immediate write
            # invalidates the unissued drain after an abort.
            assert not jobs and not waits
        else:
            assert conflicts
        if release == "reset_spill":
            assert not previous and set(off.store_jobs) == conflicts
        assert waits == conflicts
        assert waits <= (off.jobs_to_flush or set())
    finally:
        scheduler.shutdown()
