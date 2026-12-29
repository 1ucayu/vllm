"""NIXL Push with TP1 prefill and TP2 decode, delayed on one D rank at a time.

Modes: upstream, a worker-local host wait on the upstream tree, or the patch.
Only prefill sends KV to the decoder. Old X and received Y are checked per rank.
"""
import json
import multiprocessing as mp
import os
import sys
import tempfile
from pathlib import Path

from pd import REVISION, drain, enqueue, finish, get_message, make_engine, producer

SLOW_CYCLES = 490_000_000


def install(worker, local_wait):
    import time
    from contextlib import ExitStack
    from unittest.mock import patch

    from pd import Observer
    from vllm.distributed.kv_transfer.kv_transfer_state import get_kv_transfer_group
    from vllm.v1.kv_offload.cpu.engines.torch import TorchCopyStream

    group = get_kv_transfer_group()
    trace = Observer(group)
    worker.kv_test = trace
    trace.handlers = ExitStack()
    send_registration = trace.wire._do_send_reg_notif

    def observe(meta):
        trace.observe(meta)
        if trace.y not in meta.metadata[0].reqs_to_recv:
            return
        if local_wait:
            # Wait for this local rank's conflicting jobs before it advertises
            # the destination. No other rank participates in this control.
            jobs = set(trace.jobs).intersection(meta.metadata[1].jobs_to_flush or ())
            if jobs:
                trace.worker.wait(jobs)
                trace.local_ready = time.monotonic_ns()

    def send(req_id, data):
        if req_id == trace.y:
            trace.sent_ns = time.monotonic_ns()
        return send_registration(req_id, data)

    trace.handlers.enter_context(patch.object(group, "handle_preemptions", observe))
    trace.handlers.enter_context(patch.object(trace.wire, "_do_send_reg_notif", send))
    trace.handlers.enter_context(patch.object(trace.worker, "submit_store", trace.submit_store))
    trace.handlers.enter_context(patch.object(
        TorchCopyStream, "submit", trace.delay_submit(TorchCopyStream.submit)
    ))
    return trace.wire.tp_rank


def reset_trace(worker, internal_id, slow_rank):
    trace = worker.kv_test
    trace.begin(SLOW_CYCLES if trace.wire.tp_rank == slow_rank else 0)
    trace.x = internal_id
    trace.local_ready = None
    trace.sent_ns = None


def capture(worker, internal_id):
    import torch

    trace = worker.kv_test
    assert len(trace.jobs) == 1
    assert not trace.worker._store_handler._job_transfers
    torch.cuda.synchronize()
    trace.old = [t.cpu() for t in trace.gpu]
    trace.y = internal_id


def arm_control(worker, internal_id):
    trace = worker.kv_test
    trace.begin(0)
    assert not trace.worker._store_handler._job_transfers
    assert not trace.adapter._unsubmitted_store_jobs
    trace.y = internal_id


def check_wire(worker, reference):
    import numpy as np
    from pd import pages

    trace = worker.kv_test
    rank = trace.wire.tp_rank
    assert len(trace.targets) >= 63
    p = np.fromfile(reference, dtype=np.int8).reshape(28, 63, 2, -1)
    d = pages(trace.wire, trace.targets[:63])
    return dict(rank=rank, transfer_bytes=len(d), wire_exact=d == p[:, :, rank, :].tobytes())


def check_store(worker, reference):
    import torch
    from pd import compare

    trace = worker.kv_test
    torch.cuda.synchronize()
    pairs = next(iter(trace.jobs.values()))
    assert len(pairs) == 64
    bad, size = compare(trace.old, trace.cpu, pairs)
    return dict(
        pages=len(pairs), bad_host=bad, compared_bytes=size,
        active_overlap=len(trace.pending),
        physical_overlap=len(set(trace.targets).intersection(b for b, _ in pairs)),
        wait_steps=trace.waiting, delay_cycles=trace.cycles,
        delayed_jobs=trace.delayed, dispatch_ns=trace.dispatch_ns,
        send_ns=trace.sent_ns, local_ready_ns=trace.local_ready,
        **check_wire(worker, reference),
    )


def set_revisit(worker, internal_id):
    worker.kv_test.revisit = internal_id


def check_restored(worker):
    import torch

    from pd import compare

    trace = worker.kv_test
    torch.cuda.synchronize()
    pairs = next(iter(trace.jobs.values()))
    restored = [(block, trace.loads[chunk]) for block, chunk in pairs]
    bad, size = compare(trace.old, trace.gpu, restored)
    trace.old = []
    return dict(
        rank=trace.wire.tp_rank, pages=len(restored), bad_restore=bad,
        compared_bytes=size,
    )


def uninstall(worker):
    worker.kv_test.handlers.close()
    del worker.kv_test


def run_consumer(channel, gpu, model, port, policy, output, reference):
    llm = make_engine(gpu, "D", model, "push", "on_compute", port)
    engine = llm.llm_engine
    rows = []
    try:
        assert get_message(channel, 360) == "ready"
        warm = [580 + i % 50 for i in range(65)]
        channel.send(("warm", warm))
        enqueue(engine, "warm", warm, 1, get_message(channel))
        finish(engine, "warm")
        assert sorted(llm.collective_rpc(install, args=(policy == "local",))) == [0, 1]
        for j, slow in enumerate([None, 0, 1, None, 1, 0, None, 0, 1]):
            drain(engine)
            assert llm.reset_prefix_cache(reset_connector=True)
            x = [4000 + (j * 101 + i * 37) % 10000 for i in range(1025)]
            y = [24000 + (j * 131 + i * 47) % 10000 for i in range(1009)]
            # Keep P/D tensor parallelism identical in the clean reference.
            # Recompute the prompt on P for each use and verify all full pages.
            control = f"tp-clean-{j}"
            channel.send((control, y))
            control_id = enqueue(engine, control, y, 4, get_message(channel))
            llm.collective_rpc(arm_control, args=(control_id,))
            clean = finish(engine, control)
            drain(engine)
            clean_wire = llm.collective_rpc(check_wire, args=(str(reference),))
            clean_bytes = reference.read_bytes()
            assert all(item["wire_exact"] for item in clean_wire)
            assert llm.reset_prefix_cache(reset_connector=True)
            name = f"tp-remote-{j}"
            channel.send((name, y))
            params = get_message(channel)
            assert reference.read_bytes() == clean_bytes
            del clean_bytes
            x_id = enqueue(engine, f"x-{j}", x, 1)
            llm.collective_rpc(reset_trace, args=(x_id, slow))
            first = finish(engine, f"x-{j}")
            y_id = enqueue(engine, name, y, 4, params)
            llm.collective_rpc(capture, args=(y_id,))
            remote = finish(engine, name)
            drain(engine)
            backup = llm.collective_rpc(check_store, args=(str(reference),))
            assert llm.reset_prefix_cache(reset_connector=False)
            x_again = enqueue(engine, f"again-{j}", x, 1)
            llm.collective_rpc(set_revisit, args=(x_again,))
            restored = finish(engine, f"again-{j}")
            reloads = llm.collective_rpc(check_restored)
            drain(engine)
            assert llm.reset_prefix_cache(reset_connector=True)
            enqueue(engine, f"local-{j}", y, 4)
            local_y = finish(engine, f"local-{j}")
            row = dict(
                sample=j, slow_rank=slow, policy=policy, backup=backup, reload=reloads,
                cached=restored.num_cached_tokens,
                x_first=list(first.outputs[0].token_ids),
                x_revisit=list(restored.outputs[0].token_ids),
                y_remote=list(remote.outputs[0].token_ids),
                y_local=list(local_y.outputs[0].token_ids),
                y_clean_pd=list(clean.outputs[0].token_ids),
                clean_wire=clean_wire,
            )
            rows.append(row)
            output.write_text(json.dumps(rows, indent=1))
            print("TP_RESULT", policy, j, "slow", slow, "bad",
                  [len(item["bad_host"]) for item in backup], "reload",
                  [len(item["bad_restore"]) for item in reloads],
                  "token match", row["x_first"] == row["x_revisit"])
            assert sorted(r["rank"] for r in backup) == [0, 1]
            assert all(r["wire_exact"] and r["physical_overlap"] for r in backup)
            assert all(bool(r["delayed_jobs"]) == (r["rank"] == slow) for r in backup)
        llm.collective_rpc(uninstall)
        for row in rows:
            assert row["cached"] == 1024
            assert row["y_remote"] == row["y_clean_pd"], row
            if policy == "candidate":
                assert all(not r["active_overlap"] and not r["bad_host"] for r in row["backup"])
                assert all(not r["bad_restore"] for r in row["reload"])
                assert row["x_first"] == row["x_revisit"]
    finally:
        engine.engine_core.shutdown()


def main(policy, output):
    model = os.environ["KV76091_MODEL"]
    assert Path(model).name == REVISION
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    devices = visible.split(",") if visible else ["0", "1", "2"]
    assert len(devices) >= 3
    port = {"base": 6720, "local": 6740, "candidate": 6760}[policy]
    ctx = mp.get_context("spawn")
    parent, child = ctx.Pipe()
    with tempfile.TemporaryDirectory() as store:
        reference = Path(store) / "prefill.int8"
        proc = ctx.Process(target=producer, args=(
            child, devices[0], model, "push", "on_compute", port, reference, True
        ))
        proc.start()
        child.close()
        try:
            run_consumer(parent, ",".join(devices[1:3]), model, port, policy, output, reference)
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
    main(sys.argv[1], Path(sys.argv[2]))
