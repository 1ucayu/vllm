"""Qwen3-0.6B, TP1 P and TP1 D on the same Singularity node.

The only timing intervention is an optional delay on the old D2H stream.
The scheduler, GPU block allocator, transfer selection and completions run
unchanged. Compare complete pages directly and check the next use of X.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
BLOCK = 16
CAPACITY = 67
DELAY_CYCLES = 210_000_000


def make_engine(gpu, side, model, mode, trigger, port):
    os.environ.update(
        CUDA_VISIBLE_DEVICES=gpu,
        VLLM_ENABLE_V1_MULTIPROCESSING="0",
        VLLM_NIXL_SIDE_CHANNEL_PORT=str(port + int(side == "D")),
        VLLM_NIXL_SIDE_CHANNEL_HOST="127.0.0.1",
        VLLM_HOST_IP="127.0.0.1",
        VLLM_KV_CACHE_LAYOUT="LBHNC",
    )
    import torch
    import vllm
    from vllm import LLM
    from vllm.config import KVTransferConfig

    wire = dict(
        kv_connector="NixlPushConnector" if mode == "push" else "NixlConnector",
        kv_role="kv_producer" if side == "P" else "kv_consumer",
        kv_buffer_device="cuda",
        kv_load_failure_policy="fail",
        kv_connector_extra_config={"kv_lease_duration": 300},
    )
    config = wire
    if side == "D":
        host = dict(
            kv_connector="OffloadingConnector",
            kv_role="kv_both",
            kv_connector_extra_config={
                "cpu_bytes_to_use": 512 << 20,
                "store_trigger": trigger,
                "blocks_per_chunk": 1,
            },
        )
        config = dict(
            kv_connector="MultiConnector",
            kv_role="kv_both",
            kv_load_failure_policy="fail",
            kv_connector_extra_config={"connectors": [wire, host]},
        )
    print("model", side, gpu, mode, trigger, vllm.__file__, torch.cuda.get_device_name(0))
    return LLM(
        model=model,
        dtype="bfloat16",
        tensor_parallel_size=len(gpu.split(",")),
        enforce_eager=True,
        async_scheduling=False,
        scheduling_policy="priority",
        max_model_len=1056,
        max_num_seqs=2,
        block_size=BLOCK,
        max_num_batched_tokens=1104,
        enable_chunked_prefill=True,
        enable_prefix_caching=True,
        num_gpu_blocks_override=384 if side == "P" else CAPACITY,
        kv_cache_memory_bytes=800 << 20,
        seed=43,
        generation_config="vllm",
        kv_transfer_config=KVTransferConfig(**config),
    )


def enqueue(engine, name, prompt, count, transfer=None, priority=0):
    from vllm import SamplingParams, TokensPrompt

    sampling = SamplingParams(
        max_tokens=count,
        temperature=0,
        ignore_eos=True,
        detokenize=False,
        extra_args={"kv_transfer_params": transfer} if transfer else None,
    )
    return engine.add_request(
        name, TokensPrompt(prompt_token_ids=prompt), sampling, priority=priority
    )


def finish(engine, name, step_hook=None):
    deadline = time.monotonic() + 240
    while time.monotonic() < deadline:
        outputs = engine.step()
        if step_hook:
            step_hook()
        for item in outputs:
            if item.request_id == name and item.finished:
                return item
    raise TimeoutError(f"Did not finish {name}")


def drain(engine):
    scheduler = engine.engine_core.engine_core.scheduler
    deadline = time.monotonic() + 240
    while scheduler.has_requests():
        if time.monotonic() > deadline:
            raise TimeoutError("Unfinished requests or KV transfers")
        engine.step()


def pages(wire, ids):
    """Copy whole KV pages in layer order, omitting the partial last page."""
    import torch

    memory = wire.device_kv_caches.memory
    assert wire.kv_cache_layout == "LBHNC"
    layers = sorted(memory.layer_spans)
    assert len(layers) == 28, layers
    rows = []
    for name in layers:
        (span,) = memory.layer_spans[name]
        view = memory.span_view(span, wire.kv_cache_config.pool_num_blocks(span.pool))
        rows.append(view[list(ids)])
    return torch.stack(rows).cpu().numpy().tobytes()


def producer(channel, gpu, model, mode, trigger, port, reference, cold_prefill=False):
    llm = make_engine(gpu, "P", model, mode, trigger, port)
    from vllm.distributed.kv_transfer.kv_transfer_state import get_kv_transfer_group

    engine = llm.llm_engine
    wire = get_kv_transfer_group().connector_worker
    channel.send("ready")
    try:
        while True:
            message = channel.recv()
            if message is None:
                break
            name, prompt = message
            if cold_prefill:
                assert llm.reset_prefix_cache(reset_connector=True)
            transfer = dict(
                transfer_id=name, do_remote_decode=True, do_remote_prefill=False,
                remote_engine_id=None, remote_block_ids=None, remote_host=None,
                remote_port=None,
            )
            enqueue(engine, name, prompt, 1, transfer)
            result = finish(engine, name)
            params = result.kv_transfer_params
            assert params and params.get("remote_block_ids"), params
            params["transfer_id"] = name
            ids = params["remote_block_ids"][0][:len(prompt) // BLOCK]
            reference.write_bytes(pages(wire, ids))
            channel.send(params)
            # The push producer must continue polling while D registers.
            drain(engine)
    finally:
        engine.engine_core.shutdown()


def get_message(channel, timeout=160):
    if not channel.poll(timeout):
        raise TimeoutError("Waiting for prefill instance")
    return channel.recv()


class Observer:
    """Collect the native worker's store plans and the independent writer's targets."""

    def __init__(self, group):
        wire, host = group.sub_connectors
        self.wire = wire.connector_worker
        self.adapter = host.connector_worker
        self.worker = self.adapter.worker
        self.handle = group.handle_preemptions
        self.submit = self.worker.submit_store
        self.wait = self.worker.wait
        self.gpu = [t.tensor for t in self.adapter._kv_caches.tensors]
        self.cpu = self.worker._endpoint._cpu_tensors
        assert len(self.gpu) == len(self.cpu) == 28
        assert self.worker._endpoint._host_memory_is_pinned
        assert self.wire.nixl_memory_type == "VRAM" and not self.wire.use_host_buffer
        self.begin(0)

    def begin(self, cycles):
        self.x = self.y = self.revisit = None
        self.cycles = cycles
        self.jobs = {}
        self.urgent = set()
        self.loads = {}
        self.targets = []
        self.events = []
        self.delayed = []
        self.pending = []
        self.waiting = 0
        self.dispatch_ns = 0
        self.inject = None
        self.wait_ms = 0.0
        self.local_ready = None
        self.wait_jobs = []
        self.handler_ms = None
        self.unread_jobs = []

    def observe_wait(self, jobs):
        start = time.monotonic_ns()
        self.wait(jobs)
        stop = time.monotonic_ns()
        if set(jobs).intersection(self.jobs):
            self.wait_ms += (stop - start) / 1e6
            self.local_ready = stop
            self.wait_jobs.extend(sorted(set(jobs).intersection(self.jobs)))

    def observe(self, meta):
        nx, off = meta.metadata
        for jid, store in off.store_jobs.items():
            if store.req_id == self.x:
                self.jobs[jid] = list(zip(
                    store.src_spec.block_ids.tolist(),
                    store.dst_spec.chunk_ids.tolist(),
                    strict=True,
                ))
                if jid in (off.jobs_to_flush or ()):
                    self.urgent.add(jid)
        for load in off.load_jobs.values():
            if load.req_id == self.revisit:
                self.loads.update(zip(
                    load.src_spec.chunk_ids.tolist(),
                    load.dst_spec.block_ids.tolist(),
                    strict=True,
                ))
        if self.y is not None and self.y in nx.reqs_to_recv:
            targets = set(nx.reqs_to_recv[self.y].local_block_ids[0])
            active = self.worker._store_handler._job_transfers
            queued = {job.job_id for job in self.adapter._unsubmitted_store_jobs}
            for jid, pairs in self.jobs.items():
                unread = jid in queued or jid in off.store_jobs or (
                    jid in active and not active[jid].stream.done()
                )
                if unread and any(b in targets for b, _ in pairs):
                    self.unread_jobs.append(jid)
        start_handle = time.monotonic_ns()
        self.handle(meta)
        if self.y is not None and self.y in nx.reqs_to_recv:
            self.handler_ms = (time.monotonic_ns() - start_handle) / 1e6
        if self.y is None or self.targets:
            return
        if self.y not in nx.reqs_to_recv:
            self.waiting += 1
            return
        self.targets = list(nx.reqs_to_recv[self.y].local_block_ids[0])
        self.dispatch_ns = time.monotonic_ns()
        active = self.worker._store_handler._job_transfers
        destinations = set(self.targets)
        for jid, pairs in self.jobs.items():
            pending = jid in active and not active[jid].stream.done()
            if pending:
                self.pending.extend(b for b, _ in pairs if b in destinations)
            self.events.append(dict(
                job=jid, pending=pending, urgent=jid in self.urgent,
                flush=jid in (off.jobs_to_flush or ()), size=len(pairs)
            ))

    def submit_store(self, job, device_ptrs, dst_spec):
        self.inject = job if job in self.jobs and job not in self.urgent else None
        try:
            return self.submit(job, device_ptrs, dst_spec)
        finally:
            self.inject = None

    def delay_submit(self, native):
        import torch

        def call(stream, batch, count):
            if self.inject is not None and self.cycles and stream._engine.device_to_cpu:
                self.delayed.append(self.inject)
                with torch.cuda.stream(stream._stream):
                    torch.cuda._sleep(self.cycles)
            return native(stream, batch, count)
        return call


def compare(old, actual, pairs):
    assert pairs
    before, after = zip(*pairs)
    bad = set()
    total = 0
    for ref, tensor in zip(old, actual, strict=True):
        expected = ref[list(before)]
        got = tensor[list(after)].cpu()
        assert expected.shape == got.shape
        invalid = (expected != got).flatten(1).any(1).tolist()
        total += expected.nbytes
        bad.update(b for b, mismatch in zip(before, invalid, strict=True) if mismatch)
    return sorted(bad), total


def trial(llm, channel, trace, trigger, j, cycles, reference):
    import torch
    from vllm.v1.request import RequestStatus

    engine = llm.llm_engine
    scheduler = engine.engine_core.engine_core.scheduler
    drain(engine)
    assert llm.reset_prefix_cache(reset_connector=True)
    trace.begin(cycles)
    spill = trigger == "on_preemption"
    x = [4000 + (j * 101 + i * 37) % 10000 for i in range(1024 if spill else 1025)]
    y = [24000 + (j * 131 + i * 47) % 10000 for i in range(1009)]
    x_name, y_name = f"x-{j}", f"y-{j}"
    channel.send((y_name, y))
    params = get_message(channel)

    if spill:
        # Two complete blocks for Z and 64 for X fill the 66 usable blocks.
        # Z's next token forces X out. The urgent tail goes to Z.
        z = [52000 + j * 50 + i for i in range(32)]
        enqueue(engine, f"z-{j}", z, 2, priority=-1)
    trace.x = enqueue(engine, x_name, x, 2 if spill else 1)
    first = engine.step()
    x_first = next(o for o in first if o.request_id == x_name)
    cold_ids = list(x_first.outputs[0].token_ids)
    assert len(cold_ids) == 1
    assert x_first.finished != spill
    # No old store is in flight at this point. The normal store is still
    # deferred, and the preemption store has not been created yet.
    assert not trace.worker._store_handler._job_transfers
    old = [t.cpu() for t in trace.gpu]
    assert len(old[0]) == CAPACITY
    if spill:
        assert scheduler.kv_cache_manager.get_num_free_blocks() == 0
        engine.step()
        assert scheduler.requests[trace.x].status is RequestStatus.PREEMPTED
        assert trace.urgent and set(trace.jobs) - trace.urgent
    assert trace.jobs, "No store for X"

    start_ns = time.monotonic_ns()
    trace.y = enqueue(engine, y_name, y, 4, params, priority=-2)
    aborted = False

    def after_dispatch():
        nonlocal aborted
        if spill and trace.targets and not aborted:
            # X has already been preempted; do not re-admit it during Y's decode.
            engine.abort_request([x_name])
            aborted = True

    result = finish(engine, y_name, after_dispatch)
    remote_ms = (time.monotonic_ns() - start_ns) / 1e6
    remote_ids = list(result.outputs[0].token_ids)
    assert len(trace.targets) >= len(y) // BLOCK
    drain(engine)
    torch.cuda.synchronize()
    sent = reference.read_bytes()
    received = pages(trace.wire, trace.targets[:len(y) // BLOCK])
    transfer_exact = sent == received
    pairs = [pair for job in trace.jobs.values() for pair in job]
    assert len(pairs) == 64, (trace.jobs, trace.events)
    reused = sorted(set(trace.targets).intersection(b for b, _ in pairs))
    bad, size = compare(old, trace.cpu, pairs)

    assert llm.reset_prefix_cache(reset_connector=False)
    trace.revisit = enqueue(engine, f"revisit-{j}", x, 1)
    again = finish(engine, f"revisit-{j}")
    restored_ids = list(again.outputs[0].token_ids)
    restored = [(b, trace.loads[c]) for b, c in pairs if c in trace.loads]
    assert len(restored) >= 63, (trace.loads, again.num_cached_tokens)
    wrong_restored, loaded_bytes = compare(old, trace.gpu, restored)
    drain(engine)
    assert llm.reset_prefix_cache(reset_connector=True)
    enqueue(engine, f"local-{j}", y, 4)
    local = finish(engine, f"local-{j}")
    local_ids = list(local.outputs[0].token_ids)

    return dict(
        sample=j, delay_cycles=cycles, delayed_jobs=trace.delayed,
        sources=len(pairs), targets=trace.targets, reused=reused,
        jobs=trace.jobs, pending_at_dispatch=trace.pending, events=trace.events,
        wait_ms=trace.wait_ms, handler_ms=trace.handler_ms, wait_jobs=trace.wait_jobs,
        unread_jobs=trace.unread_jobs,
        deferred_steps=trace.waiting, dispatch_ms=(trace.dispatch_ns-start_ns)/1e6,
        remote_ms=remote_ms, bad_host=bad, compared_bytes=size,
        transferred_bytes=len(sent), transfer_exact=transfer_exact,
        x_first=cold_ids, x_revisit=restored_ids, x_match=cold_ids == restored_ids,
        y_remote=remote_ids, y_local=local_ids, y_match=remote_ids == local_ids,
        restored_pages=len(restored), bad_restore=wrong_restored, loaded_bytes=loaded_bytes,
        x_cached=again.num_cached_tokens, y_cached=result.num_cached_tokens,
    )


def consumer(channel, gpu, model, mode, trigger, port, tree, output, reference):
    llm = make_engine(gpu, "D", model, mode, trigger, port)
    from vllm.distributed.kv_transfer.kv_transfer_state import get_kv_transfer_group
    from vllm.v1.kv_offload.cpu.engines.torch import TorchCopyStream

    group = get_kv_transfer_group()
    trace = Observer(group)
    engine = llm.llm_engine
    rows = []
    try:
        assert get_message(channel, 360) == "ready"
        warm = [580 + i % 50 for i in range(65)]
        channel.send(("warm", warm))
        enqueue(engine, "warm", warm, 1, get_message(channel))
        finish(engine, "warm")
        with (
            patch.object(group, "handle_preemptions", trace.observe),
            patch.object(trace.worker, "submit_store", trace.submit_store),
            patch.object(trace.worker, "wait", trace.observe_wait),
            patch.object(TorchCopyStream, "submit", trace.delay_submit(TorchCopyStream.submit)),
        ):
            for j in range(12):
                cycles = DELAY_CYCLES if j % 2 else 0
                row = trial(llm, channel, trace, trigger, j, cycles, reference)
                row.update(mode=mode, trigger=trigger, tree=tree)
                rows.append(row)
                print("RESULT", mode, trigger, tree, j, "delay", cycles,
                      "reused", len(row["reused"]), "pending", len(row["pending_at_dispatch"]),
                      "bad_host", len(row["bad_host"]), "bad_restore", len(row["bad_restore"]),
                      "X", row["x_match"], "Y", row["y_match"], "wire", row["transfer_exact"])
                output.write_text(json.dumps(rows, indent=1))
                assert row["reused"] and row["transfer_exact"] and row["y_match"]
                assert bool(row["delayed_jobs"]) == bool(cycles)
                if tree == "candidate":
                    # Completed spills with an acknowledged D2H need no wait.
                    assert row["deferred_steps"] == 0, row["events"]
                    assert set(row["unread_jobs"]) <= set(row["wait_jobs"]), row["events"]
                    if cycles or trigger == "on_compute":
                        assert row["unread_jobs"], row["events"]
                    assert not row["pending_at_dispatch"]
                    assert not row["bad_host"] and not row["bad_restore"] and row["x_match"]
    finally:
        engine.engine_core.shutdown()


def main(mode, trigger, tree, output):
    model = os.environ["KV76091_MODEL"]
    assert Path(model).name == REVISION
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    devices = mask.split(",") if mask else ["0", "1"]
    assert len(devices) >= 2
    port = 6100 + 20 * int(mode == "push") + 10 * int(trigger == "on_preemption") + {"base": 0, "draft": 3, "candidate": 6}[tree]
    ctx = mp.get_context("spawn")
    parent, child = ctx.Pipe()
    with tempfile.TemporaryDirectory() as store:
        reference = Path(store) / "prefill.int8"
        proc = ctx.Process(target=producer, args=(child, devices[0], model, mode, trigger, port, reference))
        proc.start()
        child.close()
        try:
            consumer(parent, devices[1], model, mode, trigger, port, tree, output, reference)
        finally:
            try:
                parent.send(None)
            except (EOFError, BrokenPipeError):
                pass
            parent.close()
            proc.join(25)
            if proc.is_alive():
                proc.terminate()
                proc.join(5)
        assert proc.exitcode == 0, proc.exitcode


if __name__ == "__main__":
    main(*sys.argv[1:4], Path(sys.argv[4]))
