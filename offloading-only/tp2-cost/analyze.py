"""Validate the raw Push trials and print per-run and paired timings in ms."""

import json
import math
import sys
from pathlib import Path
from statistics import median


def distribution(values):
    ordered = sorted(values)
    return {
        "n": len(ordered),
        "median": round(median(ordered), 5),
        "p95": round(ordered[math.ceil(0.95 * len(ordered)) - 1], 5),
        "min": round(ordered[0], 5),
        "max": round(ordered[-1], 5),
    }


def check_call(call, workers, expect_wait):
    assert call["start"] <= call["step_end"] <= call["first_token"] <= call["done"]
    assert sorted(w["rank"] for w in workers) == [0, 1]
    for w in workers:
        t = w["timing_ns"]
        assert w["wire_exact"] and w["transfer_bytes"] > 0
        assert call["start"] <= t["begin"] < t["end"] <= w["dispatch_ns"]
        assert w["dispatch_ns"] <= call["step_end"]
        if expect_wait:
            assert t["selected"] and set(t["selected"]) <= set(t["flush"])
            assert t["begin"] <= t["wait_begin"] < t["wait_end"]
            assert t["wait_end"] <= t["barrier_begin"] < t["barrier_end"] <= t["end"]
            assert w["local_ready_ns"] == t["wait_end"]
        else:
            assert (
                not t["selected"] and "wait_begin" not in t and "barrier_begin" not in t
            )


def check_trial(row, policy):
    fenced = policy == "candidate"
    assert row["policy"] == policy and row["cached"] == 1024
    assert row["y_clean_pd"] == row["y_remote"] and len(row["y_remote"]) == 4
    check_call(row["control_call_ns"], row["control"], False)
    check_call(row["call_ns"], row["backup"], fenced)
    assert sorted(w["rank"] for w in row["reload"]) == [0, 1]
    for w in row["backup"]:
        assert w["delay_cycles"] == 0 and not w["delayed_jobs"]
        assert w["wait_steps"] == 0 and w["physical_overlap"] > 0
        assert w["pages"] == 64 and w["compared_bytes"] > 0
    assert all(w["pages"] == 64 and w["compared_bytes"] > 0 for w in row["reload"])
    if fenced:
        assert all(not w["bad_host"] and not w["active_overlap"] for w in row["backup"])
        assert all(not w["bad_restore"] for w in row["reload"])
        assert row["x_first"] == row["x_revisit"]
        assert max(w["local_ready_ns"] for w in row["backup"]) <= min(
            w["send_ns"] for w in row["backup"]
        )


def read_trials(folder, policy):
    result = {}
    for batch in (0, 1):
        path = folder / f"{policy}-{batch}.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        assert len(rows) == 23
        for i, row in enumerate(rows):
            check_trial(row, policy)
            assert row["batch"] == batch and row["warmup"] == (i < 3)
            if row["warmup"]:
                continue
            sample = row["sample"]
            assert sample == 20 * batch + i - 3 and sample not in result
            result[sample] = row
    assert set(result) == set(range(40))
    return result


def costs(row):
    call = row["call_ns"]
    clean = row["control_call_ns"]
    workers = sorted(row["backup"], key=lambda w: w["rank"])
    timings = [w["timing_ns"] for w in workers]
    step = call["step_end"] - call["start"]
    reference = clean["step_end"] - clean["start"]
    values = {
        "step": step,
        "clean_step": reference,
        "step_minus_clean": step - reference,
        "first_token": call["first_token"] - call["start"],
        "four_tokens": call["done"] - call["start"],
        "max_handler": max(t["end"] - t["begin"] for t in timings),
    }
    if row["policy"] == "candidate":
        sums = []
        for rank, t in enumerate(timings):
            wait = t["wait_end"] - t["wait_begin"]
            barrier = t["barrier_end"] - t["barrier_begin"]
            sums.append(wait + barrier)
            values[f"rank{rank}_wait"] = wait
            values[f"rank{rank}_barrier"] = barrier
            values[f"rank{rank}_sum"] = wait + barrier
        values["max_rank_sum"] = max(sums)
        values["max_rank_span"] = max(
            t["barrier_end"] - t["wait_begin"] for t in timings
        )
        values["group_span"] = max(t["barrier_end"] for t in timings) - min(
            t["wait_begin"] for t in timings
        )
        values["registration_after_last_wait"] = min(
            w["send_ns"] for w in workers
        ) - max(t["wait_end"] for t in timings)
    return {k: v / 1_000_000 for k, v in values.items()}


def check_counts(rows):
    backup = [r for row in rows.values() for r in row["backup"]]
    return {
        "pairs": len(rows),
        "shards": sum(w["pages"] for w in backup),
        "overlap_per_rank": sorted({w["physical_overlap"] for w in backup}),
        "pending_at_dispatch": sum(
            any(w["active_overlap"] for w in r["backup"]) for r in rows.values()
        ),
        "bad_backups": sum(
            any(w["bad_host"] for w in r["backup"]) for r in rows.values()
        ),
        "bad_shards": sum(len(w["bad_host"]) for w in backup),
        "bad_restores": sum(
            any(w["bad_restore"] for w in r["reload"]) for r in rows.values()
        ),
        "token_changes": sum(r["x_first"] != r["x_revisit"] for r in rows.values()),
    }


def summarize(folder):
    base = read_trials(folder, "base")
    candidate = read_trials(folder, "candidate")
    for sample, b in base.items():
        c = candidate[sample]
        assert (b["x_first"], b["y_clean_pd"]) == (c["x_first"], c["y_clean_pd"])
        for key in ("physical_overlap", "transfer_bytes", "compared_bytes"):
            assert sorted(w[key] for w in b["backup"]) == sorted(
                w[key] for w in c["backup"]
            )
    main = [costs(base[i]) for i in range(40)]
    pr = [costs(candidate[i]) for i in range(40)]
    deltas = [{k: p[k] - b[k] for k in b} for b, p in zip(main, pr, strict=True)]
    report = {"base": check_counts(base), "candidate": check_counts(candidate)}
    for name, values in (
        ("base_ms", main),
        ("candidate_ms", pr),
        ("paired_delta_ms", deltas),
    ):
        report[name] = {k: distribution(v[k] for v in values) for k in values[0]}
    for batch in (0, 1):
        group = deltas[20 * batch : 20 * batch + 20]
        report[f"batch{batch}_paired_step_ms"] = distribution(v["step"] for v in group)
    return report


if __name__ == "__main__":
    root = (
        Path(sys.argv[1]) if len(sys.argv) == 2 else Path(__file__).parent / "results"
    )
    print(json.dumps(summarize(root), indent=2))
