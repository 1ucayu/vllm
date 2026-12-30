# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Record the first eviction after a delayed offload and a one-block receive."""

import json
from unittest.mock import patch

import pytest

from tests.v1.kv_connector.unit.offloading_connector.test_scheduler import (
    _nixl_offload_config,
    _offload_meta,
    _offload_reports,
)
from tests.v1.kv_connector.unit.test_nixl_simple_cpu_offload import (
    NIXL_WRAPPER_PATCH,
    FakeNixlWrapper,
)
from tests.v1.kv_connector.unit.utils import (
    create_model_runner_output,
    create_request,
    create_scheduler,
    occupy_free_blocks,
)
from vllm.v1.request import RequestStatus


@pytest.mark.parametrize("cpu_chunks", [16, 12])
@pytest.mark.parametrize("high_blocks", [0, 1, 3, 8, 15])
@patch(NIXL_WRAPPER_PATCH, FakeNixlWrapper)
def test_first_eviction(high_blocks, cpu_chunks):
    config = _nixl_offload_config(
        "NixlConnector", 1, "on_compute", cpu_chunks=cpu_chunks
    )
    config.scheduler_config.async_scheduling = False
    scheduler = create_scheduler(config, num_blocks=17)
    manager = scheduler.kv_cache_manager
    try:
        if high_blocks:
            held = occupy_free_blocks(manager, 16 - high_blocks)
            size = 4 * high_blocks
            prefix = create_request(
                num_tokens=size, common_prefix_len=size, block_size=4
            )
            assert manager.allocate_slots(prefix, size) is not None
            manager.free(prefix)
            manager.free_block_ids(held)

        writer = create_request(
            num_tokens=64, common_prefix_len=64, block_size=4, max_tokens=1
        )
        scheduler.add_request(writer)
        fill = scheduler.schedule()
        stores = _offload_meta(fill).store_jobs
        assert stores
        scheduler.update_from_output(fill, create_model_runner_output([writer]))
        probe = create_request(num_tokens=65, common_prefix_len=64, block_size=4)
        cached, initial, _ = manager.get_computed_blocks(probe)
        (physical,) = cached.get_block_ids()
        assert initial == 64 and len(physical) == 16
        assert physical == list(range(17 - high_blocks, 17)) + list(
            range(1, 17 - high_blocks)
        )
        submitted = [job.src_spec.block_ids.tolist() for job in stores.values()]
        assert sum(map(len, submitted)) == cpu_chunks
        before = [item.block_id for item in manager.iter_free_block_hashes(16)]
        reader = create_request(
            num_tokens=4, block_size=4, do_remote_prefill=True, num_remote_blocks=1
        )
        scheduler.add_request(reader)
        first = scheduler.schedule()
        waited = reader.status == RequestStatus.WAITING
        held_queue = [item.block_id for item in manager.iter_free_block_hashes(16)]
        if waited:
            scheduler.update_from_output(
                first,
                create_model_runner_output(
                    [], kv_connector_worker_meta=_offload_reports(stores)
                ),
            )
            scheduler.schedule()
        assert reader.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        (victim,) = manager.get_block_ids(reader.request_id)[0]
        _, hit, _ = manager.get_computed_blocks(probe)
        assert hit == 4 * physical.index(victim)
        print(
            "OBSERVATION",
            json.dumps(
                dict(
                    high_blocks=high_blocks,
                    cpu_chunks=cpu_chunks,
                    submitted=submitted,
                    free_after_first_step=held_queue,
                    physical=physical,
                    free_before=before,
                    waited=waited,
                    victim=victim,
                    hit_before=initial // 4,
                    hit_after=hit // 4,
                )
            ),
        )
    finally:
        scheduler.shutdown()
