"""Exercise the vLLM scheduler and native D2H worker on one CUDA device.

NIXL produces scheduler metadata only. An independent CUDA stream writes the
allocated destinations, so this probe does not measure network transfer.
"""
from __future__ import annotations

import copy
import json
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

import torch

from tests.config_utils import create_test_vllm_config
from tests.v1.kv_connector.unit.test_nixl_simple_cpu_offload import (
    NIXL_WRAPPER_PATCH,
    FakeNixlWrapper,
)
from tests.v1.kv_connector.unit.utils import (
    as_single_stage,
    create_model_runner_output,
    create_request,
    create_scheduler,
    make_kv_cache_group,
)
from vllm.config import CacheConfig, KVTransferConfig, VllmConfig, set_current_vllm_config
from vllm.distributed import (
    cleanup_dist_env_and_memory,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm.distributed.kv_transfer.kv_connector.v1 import KVConnectorRole
from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
    MultiKVConnectorWorkerMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import (
    OffloadingConnector,
)
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheTensor
from vllm.v1.kv_cache_layout import KVCacheLayout
from vllm.v1.kv_offload.cpu.engines.torch import TorchCopyStream
from vllm.v1.request import RequestStatus
from vllm.v1.worker.utils import allocate_kv_cache

BLOCK = 16
PAGES = 32
LAYERS = 28
DELAY = 85_000_000


def setup(case, index):
    n = 1 + PAGES + (PAGES + 1)
    trigger = "on_preemption" if case == "spill" else "on_compute"
    host = dict(
        kv_connector="OffloadingConnector",
        kv_role="kv_both",
        kv_connector_extra_config=dict(cpu_bytes_to_use=128 << 20, store_trigger=trigger),
    )
    children = [dict(kv_connector="NixlConnector", kv_role="kv_consumer")]
    children.insert(index, host)
    config = create_test_vllm_config(
        cache_config=CacheConfig(block_size=BLOCK),
        kv_transfer_config=KVTransferConfig(
            kv_connector="MultiConnector",
            kv_role="kv_both",
            kv_connector_extra_config={"connectors": children},
        ),
    )
    config.cache_config.kv_cache_layout = "LBHNC"
    config.scheduler_config.async_scheduling = False
    config.scheduler_config.policy = "priority"
    layer = AttentionSpec(
        block_size=BLOCK, num_kv_heads=4, head_size=64, dtype=torch.bfloat16
    )
    names = [f"layer.{i}" for i in range(LAYERS)]
    size = layer.page_size_bytes
    spec = as_single_stage(KVCacheConfig(
        num_blocks=n,
        kv_cache_groups=[make_kv_cache_group(names, layer)],
        kv_cache_tensors=[KVCacheTensor(
            size=n * size * LAYERS, layers=names,
            block_stride=size, layer_stride=n * size,
        )],
    ))
    scheduler = create_scheduler(config, num_blocks=n, kv_cache_config=spec)
    worker_config = copy.copy(config)
    worker_config.kv_transfer_config = KVTransferConfig(**host)
    worker = OffloadingConnector(worker_config, KVConnectorRole.WORKER, spec)
    views = allocate_kv_cache(spec, torch.device("cuda"), KVCacheLayout.LBHNC, [BLOCK])
    worker.register_kv_caches(views)
    return scheduler, worker


def trial(case, index, delay):
    scheduler, offload = setup(case, index)
    adapter = offload.connector_worker
    backend = adapter.worker
    gpu = [item.tensor for item in adapter._kv_caches.tensors]
    cpu = backend._endpoint._cpu_tensors
    assert len(gpu) == len(cpu) == LAYERS
    assert backend._endpoint._host_memory_is_pinned
    external = torch.cuda.Stream()
    original_submit = TorchCopyStream.submit
    jobs = {}
    submitted = []
    targets = []
    pending = []
    step_count = 0
    admission_steps = 0
    at_submit = 0
    initial_ids = []
    resumed_ids = []

    def submit(stream, batch, num_ops):
        if stream._engine.device_to_cpu:
            submitted.append(num_ops)
            if delay:
                with torch.cuda.stream(stream._stream):
                    torch.cuda._sleep(delay)
        return original_submit(stream, batch, num_ops)

    def run_step(running):
        nonlocal targets, pending, step_count, at_submit, initial_ids, resumed_ids
        out = scheduler.schedule()
        step_count += 1
        assert writer.status is RequestStatus.RUNNING
        ids = list(scheduler.kv_cache_manager.get_block_ids(writer.request_id)[0])
        if step_count == 1:
            initial_ids = ids
        else:
            resumed_ids = ids
            assert len(ids) == PAGES + 1 and set(ids).isdisjoint(initial_ids)
        meta = out.kv_connector_metadata.metadata
        nx, stores = meta[1 - index], meta[index]
        for job_id, job in stores.store_jobs.items():
            if job.req_id == writer.request_id:
                jobs[job_id] = list(zip(
                    job.src_spec.block_ids.tolist(),
                    job.dst_spec.chunk_ids.tolist(), strict=True,
                ))
        offload.handle_preemptions(stores)
        offload.bind_connector_metadata(stores)
        offload.start_load_kv(None)
        if reader.request_id in nx.reqs_to_recv:
            targets = list(nx.reqs_to_recv[reader.request_id].local_block_ids[0])
        elif case == "ordered" and reader.request_id in out.num_scheduled_tokens:
            targets = list(scheduler.kv_cache_manager.get_block_ids(reader.request_id)[0])
        if targets:
            inflight = backend._store_handler._job_transfers
            pending = [
                b for j, pairs in jobs.items()
                if j in inflight and not inflight[j].stream.done()
                for b, _ in pairs if b in targets
            ]
            at_submit = time.monotonic_ns()
            target_stream = torch.cuda.current_stream() if case == "ordered" else external
            with torch.cuda.stream(target_stream):
                assert sorted(targets) == list(range(min(targets), max(targets) + 1))
                for tensor in gpu:
                    tensor[min(targets):max(targets) + 1].fill_(101)
            # From this point only the completed bytes are needed.
            return
        offload.wait_for_save()
        offload.get_finished(set())
        ack = offload.build_connector_worker_meta()
        # Only after the first attempted allocation has been refused, wait
        # for the native worker to report completion before retrying.
        if step_count == 2:
            while ack is None or not ack.completed_jobs:
                if time.monotonic_ns() - start > 10_000_000_000:
                    raise TimeoutError("Missing worker completion")
                offload.get_finished(set())
                ack = offload.build_connector_worker_meta()
            assert set(jobs) == set(ack.completed_jobs)
        offload.clear_connector_metadata()
        reports = (None, ack) if index else (ack, None)
        result = create_model_runner_output(
            running, kv_connector_worker_meta=MultiKVConnectorWorkerMetadata(reports)
        )
        scheduler.update_from_output(out, result)

    try:
        writer = create_request(
            request_id=1, block_size=BLOCK, num_tokens=PAGES * BLOCK,
            max_tokens=4,
        )
        reader = create_request(
            request_id=2, block_size=BLOCK, num_tokens=PAGES * BLOCK,
            do_remote_prefill=case != "ordered", num_remote_blocks=PAGES,
        )
        writer.prefix_cache_hit_limit = 0
        assert writer.skip_reading_external_kv
        reader.priority = 1
        stamps = torch.arange(gpu[0].shape[0], device="cuda", dtype=torch.int8) + 9
        for tensor in gpu:
            tensor.copy_(stamps[:, None])
        torch.cuda.synchronize()
        scheduler.add_request(writer)
        with patch.object(TorchCopyStream, "submit", submit):
            run_step([writer])
            assert scheduler.reset_prefix_cache(reset_running_requests=True)
            assert writer.status is RequestStatus.PREEMPTED
            scheduler.add_request(reader)
            start = time.monotonic_ns()
            while not targets:
                run_step([writer])
                admission_steps += 1
                if time.monotonic_ns() - start > 10_000_000_000:
                    raise TimeoutError(f"No progress: {case}, {writer.status}, {reader.status}")
        torch.cuda.synchronize()
        assert len(submitted) == len(jobs) == 1, (submitted, jobs)
        pairs = next(iter(jobs.values()))
        assert len(pairs) == len(targets) == PAGES
        src, dst = zip(*pairs)
        assert set(src) == set(initial_ids) == set(targets)
        bad = set()
        expected = torch.tensor(src, dtype=torch.int8)[:, None] + 9
        for tensor in cpu:
            actual = tensor[list(dst)]
            failed = (actual != expected).any(dim=1).tolist()
            bad.update(b for b, wrong in zip(src, failed, strict=True) if wrong)
        for tensor in gpu:
            assert torch.all(tensor[min(targets):max(targets) + 1] == 101).item()
        return dict(
            case=case, offload_index=index, delay_cycles=delay, steps=step_count,
            admission_steps=admission_steps, submit_ms=(at_submit-start)/1e6,
            compared_pages=len(src), compared_bytes=sum(t.shape[1] for t in cpu)*len(src),
            reused=len(set(src).intersection(targets)), pending_overlap=len(pending),
            wrong_source_ids=sorted(bad), new_contents_ok=True,
            original=initial_ids, resumed=resumed_ids, targets=targets,
        )
    finally:
        torch.cuda.synchronize()
        offload.clear_connector_metadata()
        offload.shutdown()
        scheduler.shutdown()


def main(tree, output, repeats=5):
    print("Device", torch.cuda.get_device_name(0), "tree", tree)
    rows = []
    with patch(NIXL_WRAPPER_PATCH, FakeNixlWrapper):
        for case in ("resume",):
            for index in (0, 1):
                for repeat in range(repeats):
                    for delay in (0, DELAY):
                        row = trial(case, index, delay)
                        row.update(repeat=repeat, tree=tree)
                        rows.append(row)
                        output.write_text(json.dumps(rows, indent=2))
                        print(case, index, repeat, delay, row["pending_overlap"],
                              len(row["wrong_source_ids"]), row["admission_steps"])
    for row in rows:
        assert row["reused"] == PAGES
        if tree == "candidate":
            assert row["admission_steps"] == 1
            assert row["pending_overlap"] == 0
            assert not row["wrong_source_ids"]
        else:
            assert row["admission_steps"] == 1


if __name__ == "__main__":
    torch.cuda.set_device(0)
    with tempfile.TemporaryDirectory() as rendezvous:
        with set_current_vllm_config(VllmConfig()):
            init_distributed_environment(
                world_size=1,
                rank=0,
                distributed_init_method=f"file://{rendezvous}/store",
                local_rank=0,
                backend="nccl",
            )
            initialize_model_parallel(1, 1)
            try:
                main(sys.argv[1], Path(sys.argv[2]))
            finally:
                cleanup_dist_env_and_memory()
