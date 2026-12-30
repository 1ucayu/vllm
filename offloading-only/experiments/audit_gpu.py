"""Validate recorded offloading and NIXL runs without importing vLLM."""

import json
from collections import Counter
from pathlib import Path
from statistics import median

TREES = ("base", "draft", "candidate")


def read(root, name):
    return json.loads((root / f"{name}.json").read_text())


def interval(values):
    nums = list(values)
    return [median(nums), min(nums), max(nums)]


def verify_tp(root, trees=TREES):
    results = {}
    samples = None
    for tree in trees:
        rows = read(root, f"tp-{tree}")
        schedule = [(r["sample"], r["slow_rank"]) for r in rows]
        assert len(set(i for i, _ in schedule)) == len(rows) == 9
        assert Counter(rank for _, rank in schedule) == {None: 3, 0: 3, 1: 3}
        if samples is None:
            samples = schedule
        assert schedule == samples
        results[tree] = {}
        for slow in (False, True):
            group = [r for r in rows if (r["slow_rank"] is not None) == slow]
            gaps = []
            for row in group:
                assert row["policy"] == tree
                assert row["cached"] == 1024
                assert row["y_remote"] == row["y_clean_pd"]
                assert all(b["wire_exact"] for b in row["clean_wire"])
                assert {b["rank"] for b in row["backup"]} == {0, 1}
                assert {b["rank"] for b in row["reload"]} == {0, 1}
                for b in row["backup"]:
                    delayed = b["rank"] == row["slow_rank"]
                    assert bool(b["delayed_jobs"]) == delayed
                    assert b["delay_cycles"] == (490_000_000 if delayed else 0)
                    assert b["pages"] == 64 and b["physical_overlap"] > 0
                    assert b["wire_exact"]
                    if tree == "candidate":
                        assert not b["bad_host"] and b["active_overlap"] == 0
                        assert b["wait_steps"] == 0
                if tree != "base":
                    assert all(b["wait_jobs"] for b in row["backup"])
                    first = min(b["send_ns"] for b in row["backup"])
                    last = max(b["local_ready_ns"] for b in row["backup"])
                    gaps.append((first - last) / 1e6)
                if tree == "candidate":
                    assert gaps[-1] >= 0
                    assert all(not b["bad_restore"] for b in row["reload"])
                    assert row["x_first"] == row["x_revisit"]
            backups = [b for row in group for b in row["backup"]]
            bad = [r for r in group if any(b["bad_host"] for b in r["backup"])]
            results[tree]["slow" if slow else "normal"] = dict(
                trials=len(group),
                bad_backups=len(bad),
                bad_shards=sum(len(b["bad_host"]) for b in backups),
                shards=sum(b["pages"] for b in backups),
                changed_tokens=sum(r["x_first"] != r["x_revisit"] for r in group),
                early_registration=sum(t < 0 for t in gaps),
                registration_minus_last_wait_ms=interval(gaps) if gaps else None,
                all_tp2_reference_differs=sum(
                    r["y_remote"] != r["y_local"] for r in group
                ),
            )
    return results


def verify_pd(root, trees=TREES):
    results = {}
    for mode in ("pull", "push"):
        for trigger in ("on_compute", "on_preemption"):
            name = f"{mode}-{trigger}"
            results[name] = {}
            for tree in trees:
                rows = read(root, f"{name}-{tree}")
                assert [r["sample"] for r in rows] == list(range(12))
                results[name][tree] = {}
                for slow in (False, True):
                    group = [r for r in rows if bool(r["delay_cycles"]) == slow]
                    assert len(group) == 6
                    for row in group:
                        assert row["tree"] == tree and row["mode"] == mode
                        assert row["trigger"] == trigger
                        assert row["delay_cycles"] == (
                            210_000_000 if row["sample"] % 2 else 0
                        )
                        assert bool(row["delayed_jobs"]) == slow
                        assert row["reused"] and row["sources"] == 64
                        assert row["transfer_exact"] and row["y_match"]
                        assert row["x_cached"] == 1024
                        assert row["x_match"] == (row["x_first"] == row["x_revisit"])
                        if tree != "base":
                            assert set(row["unread_jobs"]) <= set(row["wait_jobs"])
                            assert not row["pending_at_dispatch"]
                            assert not row["bad_host"] and not row["bad_restore"]
                            assert row["x_match"]
                            assert row["deferred_steps"] == 0
                            if trigger == "on_compute" or slow:
                                assert row["unread_jobs"]
                    results[name][tree]["slow" if slow else "normal"] = dict(
                        trials=len(group),
                        bad_backups=sum(bool(r["bad_host"]) for r in group),
                        changed_tokens=sum(not r["x_match"] for r in group),
                        bad_pages=sum(len(r["bad_host"]) for r in group),
                        loads_with_pending_reads=sum(
                            bool(r["pending_at_dispatch"]) for r in group
                        ),
                        waits=sum(bool(r["wait_jobs"]) for r in group),
                        **{
                            key: interval(r[key] for r in group)
                            for key in (
                                "wait_ms",
                                "handler_ms",
                                "dispatch_ms",
                                "remote_ms",
                            )
                        },
                    )
    return results


def verify_cuda(root, trees=("base", "candidate")):
    out = {}
    keys = None
    for tree in trees:
        data = read(root, f"cuda-{tree}")
        selected = {
            (r["case"], r["offload_index"], r["repeat"], r["delay_cycles"])
            for r in data
        }
        assert len(data) == len(selected) == 120
        if keys is None:
            keys = selected
        assert keys == selected
        assert all(r["new_contents_ok"] and r["tree"] == tree for r in data)
        controls = [r for r in data if r["case"] in ("ordered", "spare")]
        assert len(controls) == 40
        assert all(
            r["admission_steps"] == 1 and not r["wrong_source_ids"] for r in controls
        )
        forced = [r for r in data if r["case"] not in ("ordered", "spare")]
        if tree == "candidate":
            assert all(
                r["admission_steps"] == 1
                and not r["wrong_source_ids"]
                and not r["pending_overlap"]
                for r in forced
            )
        out[tree] = {
            k: sum(
                bool(r["wrong_source_ids"])
                for r in forced
                if bool(r["delay_cycles"]) == delay
            )
            for k, delay in (("normal", False), ("slow", True))
        }
    return out


def verify_resume(root):
    rows = read(root, "resume")
    assert len(rows) == 20
    for row in rows:
        assert row["case"] == "resume" and row["tree"] == "candidate"
        assert row["new_contents_ok"] and row["admission_steps"] == 1
        assert not row["wrong_source_ids"] and row["pending_overlap"] == 0
        assert set(row["original"]).isdisjoint(row["resumed"])
        assert sorted(row["targets"]) == sorted(row["original"])
    return len(rows)


if __name__ == "__main__":
    import sys

    root = Path(sys.argv[1])
    sync = "--sync" in sys.argv[2:]
    pair = ("base", "candidate")
    trees = pair if sync else TREES
    summary = dict(
        tp=verify_tp(root, trees),
        pd=verify_pd(root, trees),
        cuda=verify_cuda(root, ("candidate",) if sync else pair),
    )
    if not sync:
        summary["resume"] = verify_resume(root)
    print(json.dumps(summary, indent=2))
