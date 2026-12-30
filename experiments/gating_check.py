# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check admission when the CPU offload connector cannot issue any stores."""

from unittest.mock import patch

import pytest

from tests.v1.kv_connector.unit.offloading_connector.test_scheduler import (
    _nixl_offload_config,
)
from tests.v1.kv_connector.unit.test_nixl_simple_cpu_offload import (
    NIXL_WRAPPER_PATCH,
    FakeNixlWrapper,
)
from tests.v1.kv_connector.unit.utils import (
    create_model_runner_output,
    create_request,
    create_scheduler,
)
from vllm.v1.request import RequestStatus


@pytest.mark.cpu_test
@pytest.mark.parametrize("mode", ["read", "initializing"])
@pytest.mark.parametrize("connector", ["NixlConnector", "NixlPushConnector"])
@patch(NIXL_WRAPPER_PATCH, FakeNixlWrapper)
def test_store_disabled_admits_receive_immediately(connector, mode):
    config = _nixl_offload_config(connector, 1, "on_compute", cpu_chunks=4)
    config.scheduler_config.async_scheduling = False
    child = config.kv_transfer_config.kv_connector_extra_config["connectors"][1]
    options = child["kv_connector_extra_config"]
    if mode == "read":
        options["access_mode"] = "read"
    else:
        options["async_init"] = True

    scheduler = create_scheduler(config, num_blocks=5)
    try:
        writer = create_request(request_id=1, num_tokens=16, block_size=4, max_tokens=1)
        scheduler.add_request(writer)
        fill = scheduler.schedule()
        assert not fill.kv_connector_metadata.metadata[1].store_jobs
        scheduler.update_from_output(fill, create_model_runner_output([writer]))
        assert writer.is_finished()
        assert scheduler.kv_cache_manager.get_num_free_blocks() == 4

        reader = create_request(
            request_id=2,
            num_tokens=16,
            block_size=4,
            do_remote_prefill=True,
            num_remote_blocks=4,
        )
        reader.kv_transfer_params["transfer_id"] = "read-only"
        scheduler.add_request(reader)
        step = scheduler.schedule()
        receive, offload = step.kv_connector_metadata.metadata
        assert not offload.store_jobs
        print("RESULT", connector, mode, reader.status.name)
        assert reader.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        assert reader.request_id in receive.reqs_to_recv
        if connector == "NixlPushConnector":
            assert reader.request_id in receive.push_registrations
    finally:
        scheduler.shutdown()
