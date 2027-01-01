"""Paired TP1 to TP2 NIXL Push timings with snapshots outside the measured step."""

import json
import multiprocessing as mp
import os
import sys
import tempfile
from contextlib import ExitStack, suppress
from pathlib import Path
from time import monotonic_ns
from unittest.mock import patch

import ranks
from pd import (
    REVISION,
    Observer,
    drain,
    enqueue,
    finish,
    get_message,
    make_engine,
    producer,
)


def install(worker):
    from vllm.distributed.kv_transfer.kv_transfer_state import get_kv_transfer_group
    from vllm.distributed.parallel_state import get_tp_group

    group = get_kv_transfer_group()
    tp = get_tp_group()
    assert tp.world_size == 2
    trace = worker.kv_test = Observer(group)
    trace.handlers = ExitStack()
    trace.measuring = False
    trace.measurements = {}
    barrier = tp.barrier
    handle = trace.handle
    send_registration = trace.wire._do_send_reg_notif

    def handle_step(meta):
        nx, off = meta.metadata
        if not trace.y or trace.y not in nx.reqs_to_recv:
            return handle(meta)
        times = trace.measurements = {
            "flush": sorted(off.jobs_to_flush or ()),
            "selected": sorted(getattr(off, "jobs_to_wait", ())),
        }
        trace.measuring = True
        times["begin"] = monotonic_ns()
        try:
            return handle(meta)
        finally:
            times["end"] = monotonic_ns()
            trace.measuring = False

    def timed_wait(jobs):
        if not trace.measuring:
            return trace.wait(jobs)
        times = trace.measurements
        assert "wait_begin" not in times
        times["wait_begin"] = monotonic_ns()
        result = trace.wait(jobs)
        times["wait_end"] = monotonic_ns()
        return result

    def timed_barrier():
        if not trace.measuring:
            return barrier()
        times = trace.measurements
        assert "barrier_begin" not in times
        times["barrier_begin"] = monotonic_ns()
        result = barrier()
        times["barrier_end"] = monotonic_ns()
        return result

    def send(req_id, data):
        if req_id == trace.y:
            trace.sent_ns = monotonic_ns()
        return send_registration(req_id, data)

    trace.handle = handle_step
    trace.handlers.enter_context(
        patch.object(group, "handle_preemptions", trace.observe)
    )
    trace.handlers.enter_context(patch.object(trace.worker, "wait", timed_wait))
    trace.handlers.enter_context(patch.object(tp, "barrier", timed_barrier))
    trace.handlers.enter_context(patch.object(trace.wire, "_do_send_reg_notif", send))
    return trace.wire.tp_rank


def collect(worker, reference, clean):
    trace = worker.kv_test
    times = trace.measurements
    if "wait_begin" in times:
        trace.local_ready = times["wait_end"]
        trace.wait_ms = (times["wait_end"] - times["wait_begin"]) / 1e6
        trace.wait_jobs = times["selected"]
    if clean:
        item = ranks.check_wire(worker, reference)
        item["dispatch_ns"] = trace.dispatch_ns
        assert not times["selected"]
    else:
        item = ranks.check_store(worker, reference)
        assert set(trace.jobs) <= set(times["flush"])
        assert not item["delay_cycles"] and not item["delayed_jobs"]
        assert item["physical_overlap"] and item["wait_steps"] == 0
    assert trace.dispatch_ns >= times["end"] > times["begin"]
    item["timing_ns"] = times
    return item


def measure_request(engine, name):
    # Both process clocks use CLOCK_MONOTONIC on the same host. The trace
    # timestamps below verify which engine.step dispatched the transfer.
    start = monotonic_ns()
    outputs = engine.step()
    step_end = monotonic_ns()
    now = step_end
    first_token = None
    count = 1
    while now - start < 240_000_000_000:
        for result in outputs:
            if result.request_id != name:
                continue
            if first_token is None and result.outputs and result.outputs[0].token_ids:
                first_token = now
            if result.finished:
                assert first_token is not None
                return result, {
                    "start": start,
                    "step_end": step_end,
                    "first_token": first_token,
                    "done": now,
                    "steps": count,
                }
        outputs = engine.step()
        now = monotonic_ns()
        count += 1
    raise TimeoutError(name)


def validate_dispatch(call, workers, fenced):
    assert sorted(r["rank"] for r in workers) == [0, 1]
    for r in workers:
        t = r["timing_ns"]
        assert r["wire_exact"]
        assert call["start"] <= t["begin"] < t["end"] <= r["dispatch_ns"]
        assert r["dispatch_ns"] <= call["step_end"], (call, t, r)
        if fenced:
            assert t["selected"] and set(t["selected"]) <= set(t["flush"])
            assert t["begin"] <= t["wait_begin"] < t["wait_end"]
            assert t["wait_end"] <= t["barrier_begin"] < t["barrier_end"] <= t["end"]
        else:
            assert not t["selected"]
            assert "barrier_begin" not in t and "wait_begin" not in t
    if fenced:
        assert max(r["local_ready_ns"] for r in workers) <= min(
            r["send_ns"] for r in workers
        )


def trial(llm, channel, reference, sample, policy):
    engine = llm.llm_engine
    drain(engine)
    assert llm.reset_prefix_cache(reset_connector=True)
    x = [4000 + (sample * 101 + i * 37) % 10000 for i in range(1025)]
    y = [24000 + (sample * 131 + i * 47) % 10000 for i in range(1009)]
    clean_name = f"tp-clean-{sample}"
    channel.send((clean_name, y))
    request_id = enqueue(engine, clean_name, y, 4, get_message(channel))
    llm.collective_rpc(ranks.arm_control, args=(request_id,))
    clean, control_call = measure_request(engine, clean_name)
    drain(engine)
    control = llm.collective_rpc(collect, args=(str(reference), True))
    validate_dispatch(control_call, control, fenced=False)
    clean_bytes = reference.read_bytes()
    assert llm.reset_prefix_cache(reset_connector=True)

    name = f"tp-remote-{sample}"
    channel.send((name, y))
    params = get_message(channel)
    assert reference.read_bytes() == clean_bytes
    del clean_bytes
    x_id = enqueue(engine, f"x-{sample}", x, 1)
    llm.collective_rpc(ranks.reset_trace, args=(x_id, None))
    first = finish(engine, f"x-{sample}")
    y_id = enqueue(engine, name, y, 4, params)
    llm.collective_rpc(ranks.capture, args=(y_id,))
    remote, call = measure_request(engine, name)
    drain(engine)
    backup = llm.collective_rpc(collect, args=(str(reference), False))
    validate_dispatch(call, backup, fenced=policy == "candidate")

    assert llm.reset_prefix_cache(reset_connector=False)
    x_again = enqueue(engine, f"again-{sample}", x, 1)
    llm.collective_rpc(ranks.set_revisit, args=(x_again,))
    restored = finish(engine, f"again-{sample}")
    reloads = llm.collective_rpc(ranks.check_restored)
    drain(engine)
    row = {
        "sample": sample,
        "policy": policy,
        "control": control,
        "control_call_ns": control_call,
        "backup": backup,
        "call_ns": call,
        "reload": reloads,
        "cached": restored.num_cached_tokens,
        "x_first": list(first.outputs[0].token_ids),
        "x_revisit": list(restored.outputs[0].token_ids),
        "y_remote": list(remote.outputs[0].token_ids),
        "y_clean_pd": list(clean.outputs[0].token_ids),
    }
    assert row["cached"] == 1024
    assert row["y_remote"] == row["y_clean_pd"] and len(row["y_remote"]) == 4
    if policy == "candidate":
        assert all(not r["active_overlap"] and not r["bad_host"] for r in backup)
        assert all(not r["bad_restore"] for r in reloads)
        assert row["x_first"] == row["x_revisit"]
    return row


def run_consumer(channel, gpu, model, port, policy, output, reference, batch):
    llm = make_engine(gpu, "D", model, "push", "on_compute", port)
    engine = llm.llm_engine
    try:
        assert get_message(channel, 360) == "ready"
        warm = [580 + i % 50 for i in range(65)]
        channel.send(("warm", warm))
        enqueue(engine, "warm", warm, 1, get_message(channel))
        finish(engine, "warm")
        assert sorted(llm.collective_rpc(install)) == [0, 1]
        with output.open("w") as record:
            for index in range(-3, 20):
                sample = 20 * batch + index if index >= 0 else 100 + 3 * batch + index
                row = trial(llm, channel, reference, sample, policy)
                row["warmup"] = index < 0
                row["batch"] = batch
                print(json.dumps(row), file=record, flush=True)
                t = row["call_ns"]
                print(
                    "TP_COST",
                    policy,
                    sample,
                    "step_ms",
                    (t["step_end"] - t["start"]) / 1e6,
                    "wait_ms",
                    [r["wait_ms"] for r in row["backup"]],
                    "bad_pages",
                    [len(r["bad_host"]) for r in row["backup"]],
                )
        llm.collective_rpc(ranks.uninstall)
    finally:
        engine.engine_core.shutdown()


def main(policy, batch, output):
    model = os.environ["KV76091_MODEL"]
    assert Path(model).name == REVISION
    devices = os.environ.get("CUDA_VISIBLE_DEVICES", "0,1,2").split(",")
    assert len(devices) >= 3
    port = 6720 + 40 * batch + 20 * (policy == "candidate")
    context = mp.get_context("spawn")
    parent, child = context.Pipe()
    with tempfile.TemporaryDirectory() as store:
        reference = Path(store) / "prefill.int8"
        proc = context.Process(
            target=producer,
            args=(
                child,
                devices[0],
                model,
                "push",
                "on_compute",
                port,
                reference,
                True,
            ),
        )
        proc.start()
        child.close()
        try:
            run_consumer(
                parent,
                ",".join(devices[1:3]),
                model,
                port,
                policy,
                output,
                reference,
                batch,
            )
        finally:
            with suppress(EOFError, BrokenPipeError):
                parent.send(None)
            parent.close()
            proc.join(25)
            if proc.is_alive():
                proc.terminate()
                proc.join(5)
        assert proc.exitcode == 0, proc.exitcode


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), Path(sys.argv[3]))
