# Pending stores and peer loads in vLLM #78797

The [offloading-only revision](https://github.com/vllm-project/vllm/commit/1276dac3851a7f9eea3b41b7c4d762f0cb5f0dcd) of [#78797](https://github.com/vllm-project/vllm/pull/78797) uses the existing allocation callback and worker preemption hook. [Sohom Chakraborty](https://github.com/vllm-project/vllm/pull/78797#issuecomment-8226143543) proposed a worker-local wait in #79116. This comparison uses his exact [commit diff](https://github.com/sohom-cs/vllm/commit/0d7014d3c750bff45f21f8c326b8c6685a21b380) on [the same main revision](https://github.com/vllm-project/vllm/commit/76c386031f0301c2d2987a41ac2e3c5164ff8a46). All sources use the wheel built from `76c386031f`.

[Sohom and I agreed to keep the fix in #78797](https://github.com/vllm-project/vllm/pull/78797#issuecomment-8229557844). I implemented the cross-rank fence in [1276dac385](https://github.com/vllm-project/vllm/commit/1276dac3851a7f9eea3b41b7c4d762f0cb5f0dcd) and [reported the TP1 → TP2 measurements](https://github.com/vllm-project/vllm/pull/78797#issuecomment-8228210108). The local-wait control here is [0d7014d3c7](https://github.com/sohom-cs/vllm/commit/0d7014d3c750bff45f21f8c326b8c6685a21b380). The later reference draft [c6afcd26f8](https://github.com/sohom-cs/vllm/commit/c6afcd26f8e006a7a2fc71fc75da434ddb655181) also adds a TP barrier.

**Ordering boundary.** This fence covers peers that start writes or publish their destination from the worker after `handle_preemptions`. [MoRIIO WRITE publishes from the scheduler](https://github.com/vllm-project/vllm/blob/fc7281eae5be4d8908140e527118ce4a4e85f95b/vllm/distributed/kv_transfer/kv_connector/v1/moriio/moriio_connector.py#L1715-L1730) before this point. [#79141](https://github.com/vllm-project/vllm/pull/79141) proposes moving that publication to the worker. ROCm validation is still open.

## Recheck after the upstream miss-path change

[The merge commit](https://github.com/vllm-project/vllm/commit/fc7281eae5be4d8908140e527118ce4a4e85f95b) keeps [#77225](https://github.com/vllm-project/vllm/pull/77225)'s read-only fast path. A writable scheduler still records potential writes immediately, including during async initialization. The adapter keeps the allocation for peer matching once offloading is active. The worker and its TP fence are identical to `1276dac385`.

This comparison uses [main `93130e87bd`](https://github.com/vllm-project/vllm/commit/93130e87bd9222be2b12bf2eb02a369da1071a00) and `fc7281eae5`. Both used the parent wheel `49130c5489` because the exact wheel was unavailable at setup. The native sources and build inputs are identical. The three-way comparison below uses the earlier baseline shared with #79116. The recheck used the same model, prompt generator, time interventions and byte checks. [Results and per-trial files](results/sync/)

| Transfer | Store | Bad backups, no added delay | Bad backups, extra delay |
|---|---|---:|---:|
| Pull | Finish | 6/6 → 0/6 | 6/6 → 0/6 |
| Pull | Preemption | 0/6 → 0/6 | 6/6 → 0/6 |
| Push | Finish | 0/6 → 0/6 | 6/6 → 0/6 |
| Push | Preemption | 0/6 → 0/6 | 6/6 → 0/6 |

Cells show main → PR. All 96 transfers of Y matched the incoming pages and the reference tokens. For TP1 → TP2 Push the [baseline](results/sync/tp-base.json) had 6/6 bad backups with a one-sided delay. The [PR](results/sync/tp-candidate.json) had 0/6 under delay and 0/3 in the normal controls. Under delay, the first registration began 1.09–1.66 ms after the last wait returned on the PR. The [single-GPU probe](results/sync/cuda-candidate.json) also passed all 80 forced-reuse cases and 40 controls.

The focused rerun includes all three new upstream tests, 25 earlier scheduler and worker cases, the Qwen3 cancellation and restore test and 22 independent lifecycle probes. The standalone read-only and async initialization test checks that a miss skips block inspection in read mode and records the blocks when writes are allowed. The [full command lines](experiments/run-sync.sh) and [logs](results/sync/pytest.txt) identify the exact selections.

```text
Focused tests    28 passed in 31.09s
Model            1 passed, 18 warnings in 18.25s
Probes           22 passed in 21.50s
```

## TP1 prefill to TP2 decode

This comparison uses `76c386031f`, the local-wait diff `0d7014d3c7` applied to that baseline, and `1276dac385`. One producer can write both decoder shards after receiving one registration. Each trial first transfers Y into a clean decoder, then repeats the transfer while X has a pending CPU backup. The probe compares X on both ranks with the source bytes, checks each incoming shard of Y against the producer, and compares the generated Y tokens with the clean TP1 → TP2 path.

| Revision | Bad backups, normal | Bad backups, one delayed rank | Corrupt shards, one delayed rank | X token mismatches, one delayed rank |
|---|---:|---:|---:|---:|
| [Main](results/tp-base.json) | 0/3 | 6/6 | 372/768 | 1/6 |
| [0d7014d3c7 (local wait)](results/tp-draft.json) | 0/3 | 6/6 | 372/768 | 1/6 |
| [#78797](results/tp-candidate.json) | 0/3 | 0/6 | 0/768 | 0/6 |

The delayed trials inject 490,000,000 cycles into the store stream on one decoder rank at a time, three trials per rank. The first registration send began 349.68–399.98 ms before the last local wait returned with the local wait at `0d7014d3c7`. With #78797 it began 0.61–0.93 ms after the last return. Timestamps use the same host's monotonic clock. In sample 8, X hit 1,024 cached tokens and the first token changed from 424 to 509 on main and with the local wait. The TP fence kept it at 424. All 27 Y transfers matched the producer and the clean same-topology reference.

## Cost of the local wait

In a separate TP1 → TP1 comparison, the `0d7014d3c7` prototype passed all 48 Pull and Push trials. These are medians in milliseconds inside the worker's native `wait` for X's stores, including zero for a sample with no wait. Each cell has six samples. The delayed column adds 210,000,000 cycles to the background store. The raw rows also report handler, dispatch and four-token latency.

| Transfer and store trigger | No injected delay | Delayed store |
|---|---:|---:|
| [Pull, finish](results/local-wait-timing/pull-on_compute-draft.json) | 4.64 | 153.71 |
| [Push, finish](results/local-wait-timing/push-on_compute-draft.json) | 6.44 | 155.69 |
| [Pull, preemption](results/local-wait-timing/pull-on_preemption-draft.json) | 0.00 | 120.88 |
| [Push, preemption](results/local-wait-timing/push-on_preemption-draft.json) | 0.00 | 120.33 |

The normal preemption stores had already completed by dispatch. The hardware was [A100 SXM4 40 GB](results/local-wait-timing/gpu.txt) with Python 3.13.18, PyTorch 2.14.0+cu132, NIXL 1.6.0, Qwen3-0.6B BF16, eager execution, synchronous scheduling and 16-token blocks. The small block pool forces reuse. These are targeted correctness and wait-time measurements.

## Matched one-to-one NIXL runs at `1276dac385`

The table below uses `1276dac385` for all #78797 cells. Each row contains six trials without an injected delay and six with 210,000,000 added cycles. A changed source page is sufficient to count a bad backup. X's token check compares the first greedy token of the cold call with a revisit after clearing the GPU prefix cache. Every revisit hit 1,024 tokens in the CPU tier.

| Transfer | Store | Source | Bad X, normal | Changed token, normal | Bad X, delayed | Changed token, delayed |
|---|---|---|---:|---:|---:|---:|
| Pull | Finish | [Main](results/pull-on_compute-base.json) | 6/6 | 2/6 | 6/6 | 2/6 |
| Pull | Finish | [0d7014d3c7 (local wait)](results/pull-on_compute-draft.json) | 0/6 | 0/6 | 0/6 | 0/6 |
| Pull | Finish | [#78797](results/pull-on_compute-candidate.json) | 0/6 | 0/6 | 0/6 | 0/6 |
| Push | Finish | [Main](results/push-on_compute-base.json) | 0/6 | 0/6 | 6/6 | 2/6 |
| Push | Finish | [0d7014d3c7 (local wait)](results/push-on_compute-draft.json) | 0/6 | 0/6 | 0/6 | 0/6 |
| Push | Finish | [#78797](results/push-on_compute-candidate.json) | 0/6 | 0/6 | 0/6 | 0/6 |
| Pull | Preemption | [Main](results/pull-on_preemption-base.json) | 0/6 | 0/6 | 6/6 | 1/6 |
| Pull | Preemption | [0d7014d3c7 (local wait)](results/pull-on_preemption-draft.json) | 0/6 | 0/6 | 0/6 | 0/6 |
| Pull | Preemption | [#78797](results/pull-on_preemption-candidate.json) | 0/6 | 0/6 | 0/6 | 0/6 |
| Push | Preemption | [Main](results/push-on_preemption-base.json) | 0/6 | 0/6 | 6/6 | 1/6 |
| Push | Preemption | [0d7014d3c7 (local wait)](results/push-on_preemption-draft.json) | 0/6 | 0/6 | 0/6 | 0/6 |
| Push | Preemption | [#78797](results/push-on_preemption-candidate.json) | 0/6 | 0/6 | 0/6 | 0/6 |

All 144 incoming Y transfers matched the producer's 63 full pages and all four output tokens in the local decode reference. The no-delay and delayed groups on main had 2/24 and 6/24 changes to X's first token respectively. Both fixes preserved X's pages, restored bytes and output token in this single-decoder configuration.

### Waiting cost

Each entry below gives **median / minimum / maximum** milliseconds over six matching trials. Wait measures calls to the native worker's `wait` for X and includes zero when no call was needed. Handler measures all of `MultiConnector.handle_preemptions` in the dispatching step. Dispatch and four-token latency start after the producer has prepared Y. The instrumented run uses a small block pool. Pull runs the prototype, PR and main in that order. Push uses main, PR and the prototype. The measurements characterize the delay under forced reuse.

| Transfer | Store | Source | Delay | Wait | Handler | Dispatch | Four tokens |
|---|---|---|---|---:|---:|---:|---:|
| Pull | Finish | Main | None | 0.00 / 0.00 / 0.00 | 0.68 / 0.65 / 1.35 | 2.59 / 2.16 / 3.29 | 125.42 / 123.97 / 129.36 |
| Pull | Finish | Main | Added | 0.00 / 0.00 / 0.00 | 0.96 / 0.63 / 1.96 | 2.85 / 2.16 / 8.35 | 300.46 / 285.39 / 324.23 |
| Pull | Finish | 0d7014d3c7 (local wait) | None | 4.63 / 4.44 / 5.27 | 5.40 / 4.98 / 6.14 | 7.18 / 6.53 / 7.97 | 129.41 / 126.75 / 144.89 |
| Pull | Finish | 0d7014d3c7 (local wait) | Added | 177.85 / 175.01 / 187.20 | 178.80 / 175.78 / 188.52 | 180.79 / 177.57 / 190.08 | 311.35 / 304.11 / 315.17 |
| Pull | Finish | #78797 | None | 10.88 / 10.56 / 11.11 | 11.71 / 11.19 / 11.96 | 13.60 / 12.67 / 16.20 | 138.47 / 133.43 / 145.39 |
| Pull | Finish | #78797 | Added | 197.38 / 183.67 / 203.16 | 198.18 / 184.51 / 204.07 | 199.90 / 186.29 / 205.86 | 322.31 / 316.99 / 330.40 |
| Push | Finish | Main | None | 0.00 / 0.00 / 0.00 | 0.78 / 0.46 / 1.01 | 2.52 / 1.77 / 2.81 | 144.29 / 142.44 / 173.56 |
| Push | Finish | Main | Added | 0.00 / 0.00 / 0.00 | 0.70 / 0.60 / 1.52 | 2.33 / 1.91 / 3.71 | 291.36 / 284.01 / 307.53 |
| Push | Finish | 0d7014d3c7 (local wait) | None | 9.48 / 9.01 / 9.84 | 10.29 / 9.85 / 11.43 | 12.16 / 11.75 / 13.38 | 169.96 / 149.22 / 175.78 |
| Push | Finish | 0d7014d3c7 (local wait) | Added | 186.63 / 176.44 / 200.89 | 188.67 / 177.19 / 201.81 | 190.43 / 178.73 / 203.62 | 344.27 / 332.08 / 354.40 |
| Push | Finish | #78797 | None | 11.25 / 10.88 / 13.16 | 12.05 / 11.54 / 13.92 | 13.94 / 13.07 / 15.89 | 165.57 / 162.89 / 186.04 |
| Push | Finish | #78797 | Added | 194.88 / 180.84 / 203.09 | 195.57 / 181.73 / 204.59 | 197.23 / 183.63 / 207.43 | 348.11 / 340.41 / 365.38 |
| Pull | Preemption | Main | None | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.01 | 1.67 / 1.60 / 2.39 | 123.37 / 119.75 / 130.16 |
| Pull | Preemption | Main | Added | 0.00 / 0.00 / 0.00 | 0.03 / 0.02 / 0.04 | 1.54 / 1.34 / 1.97 | 271.47 / 258.35 / 275.22 |
| Pull | Preemption | 0d7014d3c7 (local wait) | None | 0.00 / 0.00 / 0.00 | 0.01 / 0.00 / 0.01 | 2.09 / 1.62 / 2.71 | 124.79 / 116.15 / 133.02 |
| Pull | Preemption | 0d7014d3c7 (local wait) | Added | 159.95 / 140.37 / 165.51 | 160.04 / 140.46 / 165.60 | 162.10 / 142.10 / 167.57 | 289.03 / 265.37 / 291.76 |
| Pull | Preemption | #78797 | None | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.01 | 1.68 / 1.57 / 2.27 | 127.59 / 123.08 / 145.23 |
| Pull | Preemption | #78797 | Added | 151.93 / 143.98 / 164.95 | 152.00 / 144.07 / 165.05 | 153.49 / 145.61 / 166.55 | 280.17 / 275.54 / 294.87 |
| Push | Preemption | Main | None | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.01 | 1.65 / 1.58 / 1.79 | 149.85 / 142.34 / 161.61 |
| Push | Preemption | Main | Added | 0.00 / 0.00 / 0.00 | 0.03 / 0.02 / 0.03 | 1.43 / 1.43 / 1.56 | 260.04 / 239.10 / 271.04 |
| Push | Preemption | 0d7014d3c7 (local wait) | None | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.01 | 1.55 / 1.47 / 1.87 | 145.34 / 137.13 / 171.40 |
| Push | Preemption | 0d7014d3c7 (local wait) | Added | 163.56 / 156.66 / 168.10 | 163.64 / 156.73 / 168.17 | 165.23 / 158.24 / 169.64 | 314.16 / 309.14 / 337.81 |
| Push | Preemption | #78797 | None | 0.00 / 0.00 / 0.00 | 0.01 / 0.00 / 0.01 | 1.67 / 1.60 / 2.21 | 148.37 / 141.88 / 158.38 |
| Push | Preemption | #78797 | Added | 155.30 / 152.44 / 161.49 | 155.39 / 152.56 / 161.55 | 157.13 / 154.79 / 163.00 | 306.02 / 303.65 / 317.07 |

A finish queues X's store for the next step. A preemption submits its background copy earlier, so the copy can finish before Y is admitted. Of the 24 trials without injected delay, #78797 called the wait for 12. With extra delay, it did so for 24/24. The probe records unread jobs at entry and verifies that they were covered by the wait and that no conflicting read remains pending at dispatch.

[Per-trial JSON and aggregate values](results/gpu-summary.json) · [Hardware, packages and wheels](results/environment.json)

## Independent CUDA writer

A single GPU runs the real scheduler, worker and native D2H transfer. An independent CUDA stream uses NIXL destination metadata to write the incoming values. There are two connector orders, two delay settings and five repeats per combination. The four forced-reuse scenarios cover finish, preemption of an in-flight writer, a new spill and reset. Main had 40/40 bad backups without injected delay and 40/40 with 85,000,000 added cycles. The PR had 0/40 in each group. All 40 ordered or spare-capacity controls passed per tree. Every admission succeeded on its first scheduling step. A further 20 trials resumed the writer on new pages while the reader took the old ones, with all restored source bytes correct.

[Main](results/cuda-base.json) · [PR](results/cuda-candidate.json) · [Resumed writer](results/resume.json)

## Scheduler and worker validation

The run on `1276dac385` passed **1,943 distinct repository tests** with five platform skips. Counts use JUnit class and case names. Repeats, the negative controls, 22 separate lifecycle probes and 16 tests imported for cross-checking from #79116 are excluded. The early selections overlap the larger suites.

| Selection | Pytest output | Newly counted passes |
|---|---|---:|
| after | 25 passed in 27.55s | 25 |
| model | 1 passed, 98 warnings in 52.38s | 1 |
| multi | 201 passed, 48 deselected in 95.73s (0:01:35) | 192 |
| non-scheduler | 588 passed, 18 warnings in 318.24s (0:05:18) | 572 |
| core | 62 passed, 316 deselected in 35.63s | 62 |
| scheduler | 671 passed in 341.38s (0:05:41) | 671 |
| backends | 420 passed, 5 skipped in 189.20s (0:03:09) | 420 |

Four skipped cases exercise real HIP batch-copy failures on AMD hardware. The fifth checks ROCm DMA behavior. All three comparison trees ran on NVIDIA A100 SXM4 40 GB GPUs.

The focused control uses main plus the new test files and an empty `jobs_to_wait` metadata field. This lets the assertions reach the missing wait. It had 19 failures and two passing cache misses. The prototype at `0d7014d3c7` passed the 12 seeded traffic cases but missed the two sync waits and additionally waited on an unrelated reset job in the asynchronous case. A control that counted the forward's suffix as a peer write failed both synchronous cases. The PR passed all 25 targeted tests, including replicated ranks with and without local store work and a failed store that must be reported to the manager.

The Qwen cancellation test admits the peer on the first step, cancels it, delivers the peer's completion, drops the GPU prefix cache and checks the CPU-backed revisit against cold generation. The [lifecycle probes](results/lifecycle.json) include Pull and Push with immediate and deferred registration. A second request under allocation pressure leaves an actual same-step spill to protect. A restarted lookup can instead discard the pending spill. The check distinguishes those paths by their actual store sources.

The worker's read-only mapping annotation accepts `KVCacheViews`. The same type check on upstream worker code reported a dictionary variance error. [Upstream type check](results/ty-main.log) · [PR type check](results/types.log) · [Ruff](results/lint.log) · [Format](results/format.log) · [Pytest output](results/pytest.txt) · [Case counts](results/pytest-summary.json)

## Run boundaries

The four-GPU allocation completed TP Push, both independent-copy controls, the resumed writer, model and focused tests, traffic seed repeats and the CPU MultiConnector selection. The allocation was interrupted during the one-to-one sweep. We retained only completed selections with their own status and output. A fresh dual-GPU job ran the entire 144-sample one-to-one comparison and a single-GPU job ran the remaining four regression selections. All three used identical production sources and the same native wheel for `76c386031f`. The first timings sent to the reviewer came from another two-GPU run of `0d7014d3c7`. The matched sweep here uses one pair of GPUs for all three implementations.

[TP status](results/tp-and-focused-status.tsv) · [Independent copy status](results/tp-and-focused-extra-status.tsv) · [Focused test status](results/tp-and-focused-check-status.tsv) · [One-to-one status](results/pd-status.tsv) · [Suite status](results/suites-status.tsv)

## Reproduce

Use a vLLM clone with main `76c386031f0301c2d2987a41ac2e3c5164ff8a46`, the [PR commit](https://github.com/vllm-project/vllm/commit/1276dac3851a7f9eea3b41b7c4d762f0cb5f0dcd) and [reference commit](https://github.com/sohom-cs/vllm/commit/0d7014d3c750bff45f21f8c326b8c6685a21b380). Set `checkout` to the clone and `bundle` to this directory. On a four-GPU Linux host, [prepare.sh](experiments/prepare.sh) builds the source overlays using temporary indexes. The [runner](experiments/run.sh) creates an isolated environment and runs the [Pull and Push probe](experiments/pd.py), [TP probe](experiments/ranks.py) and tests. The TP probe uses the first three GPUs. The one-to-one probes in this run use the first two.

```bash
git -C "$checkout" fetch --no-tags https://github.com/1ucayu/vllm.git 1276dac3851a7f9eea3b41b7c4d762f0cb5f0dcd
git -C "$checkout" fetch --no-tags https://github.com/sohom-cs/vllm.git 0d7014d3c750bff45f21f8c326b8c6685a21b380
trial=$(mktemp -d)
bash "$bundle/experiments/prepare.sh" "$checkout" "$trial/source"
(
  cd "$trial/source"
  CUDA_VISIBLE_DEVICES=0,1,2,3 bash run.sh "$trial/logs"
)
python "$bundle/experiments/audit_gpu.py" "$trial/logs"
```

The default command runs all phases. To reproduce the two separate runs, give `prepare.sh` a third argument of `pd` or `unit`. Run the generated `run.sh` on two GPUs for `pd` or one for `unit`. The recorded commands are in [the dual-GPU entrypoint](experiments/pd.sh) and [the remaining suite selections](experiments/unit.sh). Each status row contains a phase name, actual exit code and expected exit code. Controls reproduce the original failure with an expected exit code of 1. Check the assertion excerpts as well as the exit codes.

Use the `sync` option for [the #77225 recheck](#recheck-after-the-upstream-miss-path-change). The first three ranks run TP Push. The fourth GPU runs focused tests and single-GPU checks. The four cards then run the Pull and Push pairs on disjoint device sets.

```bash
git -C "$checkout" fetch --no-tags https://github.com/1ucayu/vllm.git fc7281eae5be4d8908140e527118ce4a4e85f95b
bash "$bundle/experiments/prepare.sh" "$checkout" "$trial/sync" sync
(
  cd "$trial/sync"
  CUDA_VISIBLE_DEVICES=0,1,2,3 bash run.sh "$trial/recheck"
)
python "$bundle/experiments/audit_gpu.py" "$trial/recheck" --sync
```
