# A100 reproduction for unordered MultiConnector loads

The tests check whether a native KV offload store preserves the old bytes when another connector writes to the same physical blocks. They run the same prompts on [upstream ff595acadf](https://github.com/vllm-project/vllm/commit/ff595acadf72f8c64e1b7355431aab25bb09d2fc) and [the candidate cda48c8b31](https://github.com/1ucayu/vllm/commit/cda48c8b31ad59c997eb693f746cced2ba84f39d). The original issue was raised during the [review of #76091](https://github.com/vllm-project/vllm/pull/76091#issuecomment-7921667973).

The inputs are synthetic token IDs. The tests deliberately constrain the GPU block pool. Each pair uses the same hardware and binary extensions. The candidate changes the Python scheduler-side connectors. The exact model, driver, wheel and pytest output are recorded alongside the raw samples. Python 3.13.18, PyTorch 2.14.0+cu132, NIXL 1.6.0 and Qwen3-0.6B revision `c1899de289a04d12100db370d81485cdf75e47ca` were used. The model runs use BF16, 16 tokens per block, eager execution, synchronous scheduling and batch invariance.

## Measured outcomes

All eleven added cases failed at the premature allocation assertions on upstream and passed on the candidate. Across the overlapping test selections, 946 distinct candidate cases passed. The [pytest excerpts](results/cuda/pytest.txt) report each selection separately. [Production type checking](results/cuda/types.log) passed. Including tests reproduced the same 15 pre-existing `KVCacheEvent` diagnostics on [base](results/cuda/ty-base.log) and [candidate](results/cuda/ty-candidate.log), with only source line offsets changing.

On one A100, 80/80 trials with forced source reuse corrupted at least one old backup page on [base](results/cuda/cuda-base.json), compared with 0/80 on the [candidate](results/cuda/cuda-candidate.json). Both trees passed all 40 controls. This uses actual device copies with an independent CUDA stream standing in for the incoming writer. The [two-device results](results/pd/) below use real NIXL.

For X, one changed source page is sufficient to count a bad backup. A token mismatch compares the first token of the cold X and its CPU-backed revisit. The two-GPU run uses 12 paired prompts per row, evenly split between normal timing and an extra 210,000,000 cycles on the background D2H stream. The table shows the number of affected trials, base → candidate. Times are measured on D without injected delay, in ms, as median [min, max] over six trials. P prepared Y before the timed section.

| Store | Y transfer | Bad backups, normal | X mismatches, normal | Bad backups, delayed | X mismatches, delayed | Y base | Y candidate |
|---|---|---:|---:|---:|---:|---:|---:|
| Finish | Pull | 6 → 0 | 2 → 0 | 6 → 0 | 2 → 0 | 127.1 [125.2, 140.8] | 142.0 [138.9, 153.5] |
| Finish | Push | 0 → 0 | 0 → 0 | 6 → 0 | 2 → 0 | 139.0 [132.8, 153.9] | 148.7 [138.3, 169.1] |
| Preemption | Pull | 0 → 0 | 0 → 0 | 6 → 0 | 1 → 0 | 117.7 [113.9, 117.8] | 124.3 [115.4, 128.7] |
| Preemption | Push | 0 → 0 | 0 → 0 | 6 → 0 | 1 → 0 | 141.7 [133.5, 150.9] | 152.1 [144.9, 162.8] |

Sample 8 in [Pull / finish on base](results/pd/pull-on_compute-base.json) and [on the candidate](results/pd/pull-on_compute-candidate.json) had no injected delay. Both reused 62 of 64 source blocks and hit 1,024 tokens on the X revisit. On base, 62 host pages had changed and the first token changed from 424 to 309. On the candidate all pages matched and the first token stayed 424. The four tokens and 63 complete KV pages of Y matched the reference on both trees for all 96 trials.

In the [TP1 → TP2 runs](results/ranks/), each policy used three controls and six tests with a delay of 490,000,000 cycles on one rank. All three policies preserved X in the controls. Under the one-sided delay, 6/6 backups changed on base, 6/6 with the local wait, and 0/6 on the candidate. For both affected policies, only the slower rank's 62 overlapping shards changed in each trial. Each had a token mismatch on one of the six X revisits. In the local-wait trials, the earlier rank entered the registration send routine 345.5–382.2 ms before the later rank's wait returned. This is a timing diagnostic for the injected delays.

All 27 TP1 → TP2 Y outputs matched the clean run with the same topology. A separate all-TP2 reference differed on two of the nine distinct inputs for every policy, including when X was absent. The raw output retains both controls.

### Single-GPU recheck

After [#77539](https://github.com/vllm-project/vllm/pull/77539) moved the scheduler into its own package, the single-GPU run compared [main at 06d3f1292b](https://github.com/vllm-project/vllm/commit/06d3f1292bf7e46dffa53b935ea64bf1951c9cf0) with [the updated PR at 6eacca2701](https://github.com/1ucayu/vllm/commit/6eacca2701223e57fb01292d72935eb8a8777b00). The multi-GPU measurements above use the original pair of commits.

On an A100 SXM4 40 GB, all eleven [regressions](results/cuda-6eacca2701/pytest.txt) caught premature allocation on main and passed on the updated PR. With an independent CUDA stream writing the incoming KV, 80/80 forced-reuse trials had at least one corrupted backup page on [main](results/cuda-6eacca2701/cuda-base.json) and 0/80 on [the PR](results/cuda-6eacca2701/cuda-candidate.json). Half of the 80 trials per tree used no injected delay. Both trees admitted all 40 ordered-writer and spare-capacity controls on the first attempt and preserved their backups.

To repeat this check, use the following values in [Reproduce](#reproduce). In the copied `run.sh`, set `native=2cf11e0663cfc6df76b5d6023ff3fbb4adee3fc0` in place of `native=$base` to select the [same wheel](results/cuda-6eacca2701/wheel.txt). The native sources and build inputs match the recheck base.

```bash
phase=cuda
base=06d3f1292bf7e46dffa53b935ea64bf1951c9cf0
head=6eacca2701223e57fb01292d72935eb8a8777b00
```

### A100 PCIe recheck

The next main sync included [#78550](https://github.com/vllm-project/vllm/pull/78550), which changes CPU retention at request finish. The patch relative to main remained byte-for-byte identical. This run compared [61a780da71](https://github.com/vllm-project/vllm/commit/61a780da7105ca6720080773c1aa3f5762691549) with [ba504345de](https://github.com/1ucayu/vllm/commit/ba504345deff48563b8a23a69b6077c44e674170) on an [A100 PCIe 80 GB](results/cuda-ba504345de/gpu.txt). The upstream version and hardware both changed between runs.

The cells count trials with any corrupted backup page, [base](results/cuda-ba504345de/cuda-base.json) → [PR](results/cuda-ba504345de/cuda-candidate.json). Each cell covers both child orders, with five trials per order on each tree.

| Independent-stream probe | No added delay | 85,000,000 extra D2H cycles |
|---|---:|---:|
| Request finish | 10/10 → 0/10 | 10/10 → 0/10 |
| Cache reset | 10/10 → 0/10 | 10/10 → 0/10 |
| Preempt with a store in flight | 0/10 → 0/10 | 10/10 → 0/10 |
| New preemption spill | 0/10 → 0/10 | 10/10 → 0/10 |
| Spare capacity | 0/10 → 0/10 | 0/10 → 0/10 |
| Ordered writer | 0/10 → 0/10 | 0/10 → 0/10 |

In the two preemption rows without added delay, 13 of 20 base trials dispatched with a pending read. All 20 backups matched. We count corruption by comparing the actual CPU bytes. Both trees admitted all 40 controls on the first attempt.

The 11 new cases failed on the original allocation assertions on this base and passed on the PR. The 946 distinct repository cases passed again. We also ran 79 retention cases for 1,025 distinct passes. The [pytest excerpts](results/cuda-ba504345de/pytest.txt) give the times for each selection. The additional command was run in the candidate tree.

```bash
.venv/bin/python -m pytest -q --disable-warnings --tb=short \
  tests/v1/kv_connector/unit/offloading_connector/test_retention.py \
  tests/v1/kv_offload/cpu/test_retention.py \
  tests/v1/kv_offload/tiering/test_tiering_offloading.py::TestTieringOffloadingManager::test_a_key_report_reaches_the_leases_of_the_primary_tier
# 79 passed in 41.79s
```

Use the following values in [Reproduce](#reproduce). Set `native=06d3f1292bf7e46dffa53b935ea64bf1951c9cf0` in place of `native=$base` in the copied launcher for the [same native wheel](results/cuda-ba504345de/wheel.txt).

```bash
phase=cuda
base=61a780da7105ca6720080773c1aa3f5762691549
head=ba504345deff48563b8a23a69b6077c44e674170
```

### Waiting allocation and preemption

The [scheduler probe](experiments/test_waiting_order.py) checks whether a failed waiting allocation can preempt a running request and retry within the same scheduling step. It uses the scheduler, block allocator and connector metadata from the tested commit. The NIXL wrapper and worker reports are simulated. Python profiling records calls and returns during each `schedule()`.

The [6eacca2701 trace](results/cuda-6eacca2701/waiting-order.txt) and [ba504345de trace](results/cuda-ba504345de/waiting-order.txt) cover FCFS and priority scheduling, synchronous and asynchronous scheduling, Pull and Push, and one or two waiting requests. The 80 step records match across runs. All 16 combinations followed the same sequence.

1. A 15-token request holds four 4-token blocks. The next token still fits. In the two-waiter case, the smaller receive takes two extra blocks before the larger receive fails to fit.
2. The failed allocation ends the waiting pass. The running request needs a fifth block on the following step. That step preempts it, creates a spill and skips waiting lookups.
3. On the next pass the large receive is blocked while the spill is pending. After an explicit completion report and cancellation of the preempted request, the large receive obtains its blocks.

The 16 diagnostics are separate from the repository test counts. To run them, set `bundle` to the absolute path of this snapshot. Use a disposable checkout of either PR commit with the corresponding single-GPU environment and run from its root.

```bash
probe=tests/v1/kv_connector/unit/offloading_connector/test_waiting_order.py
cp "$bundle/experiments/test_waiting_order.py" "$probe"
.venv/bin/python -m pytest -s -q --disable-warnings --tb=short "$probe"
# 6eacca2701   16 passed in 21.82s
# ba504345de   16 passed in 8.74s
```

### Review follow-up

The [review update](https://github.com/vllm-project/vllm/commit/fcf0659bcb91a518f0bb8425a80eb09d28da1aa6) protects the original source IDs even after the request has resumed on other blocks. This run used the native wheel from [main at 61a780da71](https://github.com/vllm-project/vllm/commit/61a780da7105ca6720080773c1aa3f5762691549). The comparison for the review comments is [the previous PR at ba504345de](https://github.com/1ucayu/vllm/commit/ba504345deff48563b8a23a69b6077c44e674170) versus `fcf0659bcb`.

The new Pull and Push cases give the writer four blocks, preempt it with a prefix-cache reset, then let it resume on five fresh blocks with external reads disabled. On the previous PR, the receiver got blocks 1–4 while the old store was pending. On the updated PR the receiver waited through the first worker report and received those four blocks after the second. To compare the two trees, copy just the revised scheduler test into a temporary checkout of `ba504345de` and run the following command on each tree.

```bash
.venv/bin/python -m pytest -q --disable-warnings --tb=short \
  tests/v1/kv_connector/unit/offloading_connector/test_scheduler.py::test_nixl_cannot_overwrite_a_pending_store -k resume
# ba504345de   2 failed, 8 deselected in 16.45s
# fcf0659bcb   2 passed, 8 deselected in 3.81s
```

For the full [regression selection](results/review-fcf0659bcb/pytest.txt), the same 13 tests failed at their allocation assertions on main and passed on the updated PR. The [16 scheduling traces](results/review-fcf0659bcb/waiting-order.txt) matched the earlier call order. The `example-previous` and `example-candidate` entries in this log used Qwen3-0.6B in place of Llama-3.2-1B-Instruct. Both runs used the same Qwen revision as the cancellation case. The earlier event assertion failed at index 2, where the connector now records `protect_pending_stores`.

The A100 SXM4 40 GB independent-stream probe recorded 22/40 bad backups with no added delay and 40/40 with added delay on [main](results/review-fcf0659bcb/cuda-base.json). The [updated PR](results/review-fcf0659bcb/cuda-candidate.json) recorded 0/40 in both settings. Both trees passed the 40 controls. To repeat these trials, set `phase=cuda`, `base=61a780da7105ca6720080773c1aa3f5762691549` and `head=fcf0659bcb91a518f0bb8425a80eb09d28da1aa6` in [Reproduce](#reproduce).

#### ExampleConnector event order

The [original GPU test](results/review-fcf0659bcb/llama-pytest.txt) also ran with the specified Meta Llama-3.2-1B-Instruct checkpoint from the Azure ML Meta registry, version 5. Both checkouts used the same locally staged weights and tokenizer at the model's original relative path. On `ba504345de`, event 2 (zero-based) was `protect_pending_stores` where the group-ID query was expected. On `fcf0659bcb` the test passed for both cache-hit runs. The two children record the protection call after lookup, regardless of which supplied the hit.

```bash
.venv/bin/python -m pytest -q --disable-warnings --tb=short \
  tests/v1/kv_connector/unit/test_multi_connector.py::test_multi_example_connector_consistency
# ba504345de   1 failed in 161.92s (0:02:41)
# fcf0659bcb   1 passed in 31.46s
```

Counting the Llama case once, the review run passed 1,028 distinct repository cases. The Qwen repeat, the 16 scheduling diagnostics and the independent-stream trials are separate.

#### Resumed writer on CUDA

The same A100 model ran a separate byte comparison for the resume case. The scheduler gave the writer blocks 1–32 and queued its native GPU-to-CPU store. After preemption the writer resumed on 33–65. An independent CUDA stream simulated the incoming NIXL write to 1–32. Both trees used the same input bytes, 28 layers, 32 pages and 14 MiB per trial.

On [ba504345de](results/review-fcf0659bcb/resume-previous.json) all 20 trials admitted the receive on the first attempt while the store was pending. All 640 page comparisons failed. On [fcf0659bcb](results/review-fcf0659bcb/resume-candidate.json) the first attempt waited, then the same destinations were allocated after the worker completion report. All 640 comparisons passed. The incoming bytes matched on both trees. Each tree ran five trials per connector order and delay setting. Ten had no added delay and ten added 85,000,000 cycles to the store stream.

The [resume probe patch](experiments/resume-probe.patch) adapts the single-GPU program. It polls for actual worker completion only if the first allocation was refused. To run it, set `previous` and `candidate` to absolute paths of the two checkouts and `py` to the Python executable from the same environment. Start in this snapshot.

```bash
bundle=$PWD
probe_dir=$(mktemp -d)
mkdir "$probe_dir/experiments"
cp experiments/stream_probe.py "$probe_dir/experiments/"
(
  cd "$probe_dir"
  git apply "$bundle/experiments/resume-probe.patch"
)
probe="$probe_dir/experiments/stream_probe.py"
(
  cd "$previous"
  PYTHONPATH="$PWD" "$py" "$probe" previous "$probe_dir/resume-previous.json"
)
(
  cd "$candidate"
  PYTHONPATH="$PWD" "$py" "$probe" candidate "$probe_dir/resume-candidate.json"
)
```

### Pending spills

The [follow-up commit](https://github.com/vllm-project/vllm/commit/f43830ee32763a892e28a9b0a0ece2cc6f8393be) covers the interval between a cache reset that preempts a writer and construction of its spill. The test starts a higher-priority remote reader while the writer has no transfer job. It checks both NIXL Pull and Push, with the writer either still preempted or aborted after the reset. The first attempt must leave the reader waiting. The next two attempts report one worker completion each. Only after both reports can the receive use blocks 1–4.

The [new cases](results/spill-f43830ee32/pytest.txt) ran on [fcf0659bcb](https://github.com/vllm-project/vllm/commit/fcf0659bcb91a518f0bb8425a80eb09d28da1aa6) with the revised scheduler test copied in, then on `f43830ee32`. The earlier version started the two aborted-writer receives too early. Both non-aborted controls passed. All four cases passed on the fix.

```bash
.venv/bin/python -m pytest -q --disable-warnings --tb=short \
  tests/v1/kv_connector/unit/offloading_connector/test_scheduler.py::test_nixl_cannot_overwrite_a_pending_store \
  -k 'abort_spill or reset_spill'
# fcf0659bcb   2 failed, 2 passed, 10 deselected in 17.71s
# f43830ee32   4 passed, 10 deselected in 5.27s
```

On an A100 SXM4 40 GB the full 17-case selection failed at the allocation assertions on main and passed on the updated PR. The independent CUDA writer recorded 39/40 and 40/40 bad backups respectively without and with extra D2H delay on [main](results/spill-f43830ee32/cuda-base.json). The [PR](results/spill-f43830ee32/cuda-candidate.json) passed all 80 forced reuse trials, all 40 controls and all 20 [resumed-writer trials](results/spill-f43830ee32/resume.json).

To run the main comparison, use `phase=cuda`, `base=61a780da7105ca6720080773c1aa3f5762691549` and `head=f43830ee32763a892e28a9b0a0ece2cc6f8393be` in [Reproduce](#reproduce). The native wheel came from the same base. Use the separate commands above for the Llama consistency test, retention tests, scheduler traces and resumed-writer probe.

The [test excerpts](results/spill-f43830ee32/pytest.txt) cover 1,032 distinct passing repository cases on `f43830ee32` after deduplication by JUnit class and test name. These comprise 651 scheduler cases, 196 MultiConnector CPU cases, 104 worker and metadata cases, 79 retention cases, one Qwen cancellation test and the Llama ExampleConnector test. The [16 scheduling traces](results/spill-f43830ee32/waiting-order.txt) and four HiSparse diagnostics below are additional checks. Ruff, formatting and runtime type checking passed. The test files showed the same 15 existing `KVCacheEvent` diagnostics on main and the PR.

#### HiSparse deferred receives

A [separate scheduler check](experiments/deferred_check.py) used an asynchronous scheduler with HiSparse host and indexer groups. A deterministic test transport supplied a synchronous hit. A simulated failure of that load forced preemption through `update_from_output` while another decode step was in flight. This enabled the scheduler's deferred receive path. Half the cases cancelled the writer before the next allocation. The NIXL wrapper and model outputs were simulated.

In the [four paired cases](results/spill-f43830ee32/deferred.txt), both versions kept the original spill sources 1–4. On `fcf0659bcb`, aborting the writer let NIXL Pull and Push reserve those same IDs as deferred receive destinations. On `f43830ee32`, the reader stayed in `WAITING` with no assigned destinations. Both non-aborted controls passed. This check measures allocation overlap. The separate resumed-writer CUDA probe compares bytes.

Set `bundle` to the absolute path of this snapshot and run the following from each disposable checkout with the regression environment.

```bash
probe=tests/v1/kv_connector/unit/offloading_connector/test_deferred_check.py
cp "$bundle/experiments/deferred_check.py" "$probe"
.venv/bin/python -m pytest -s -q --disable-warnings --tb=short "$probe"
# fcf0659bcb   2 failed, 2 passed in 15.21s
# f43830ee32   4 passed in 4.01s
```

### Partial finish drain

The [next review](https://github.com/vllm-project/vllm/pull/78797#discussion_r5093830904) concerns a writer that finishes with only two of its four chunks stored. A three-chunk CPU cache holds a seed and the writer's first two chunks. The drain can evict the seed for one more chunk. While a decode is in flight, HiSparse defers the receive's allocation callback.

On [f43830ee32](https://github.com/vllm-project/vllm/commit/f43830ee32763a892e28a9b0a0ece2cc6f8393be), a three-block receive got `[1, 4, 5]` and a five-block receive got `[1, 2, 3, 4, 5]`. Both took blocks 4 and 5 from the unstored tail. [06dbb76cfb](https://github.com/vllm-project/vllm/commit/06dbb76cfba6d517beb880e46af558753a484683) protects the tail before allocation. The small receive can use the three remaining blocks immediately. The large one waits, then proceeds after the third chunk is stored and the CPU cache declines the last chunk. These scheduler cases use the NIXL test wrapper and simulated worker reports.

Copy the revised `test_scheduler.py` into a disposable checkout of `f43830ee32`, then run this command there and on `06dbb76cfb`. The [assertion excerpts](results/drain-06dbb76cfb/pytest.txt) include the two destination sets and the test summaries.

```bash
.venv/bin/python -m pytest -q --disable-warnings --tb=short \
  tests/v1/kv_connector/unit/offloading_connector/test_scheduler.py::test_deferred_receive_during_partial_drain
# f43830ee32   2 failed in 16.29s
# 06dbb76cfb   2 passed in 3.95s
```

On an A100 PCIe 80 GB with the native wheel from `61a780da71`, 19 allocation cases failed on main and passed on `06dbb76cfb`. The PR passed 1,051 distinct repository cases, including 653 scheduler tests, 196 MultiConnector CPU cases, 104 worker and metadata cases, 79 retention cases, 18 deferred-free tests and the Qwen cancellation test. The earlier Llama run is counted only in the commits on which it ran. The [16 ordering checks](results/drain-06dbb76cfb/waiting-order.txt) and four HiSparse diagnostics also passed.

The independent CUDA writer recorded 60/80 bad backups on [main](results/drain-06dbb76cfb/cuda-base.json) and 0/80 on [the PR](results/drain-06dbb76cfb/cuda-candidate.json). Both trees passed all 40 controls, and the [resumed-writer probe](results/drain-06dbb76cfb/resume.json) passed all 20 cases on the PR.

Use `phase=cuda`, `base=61a780da7105ca6720080773c1aa3f5762691549` and `head=06dbb76cfba6d517beb880e46af558753a484683` in [Reproduce](#reproduce). To include the two new cases, add `"$unit/offloading_connector/test_scheduler.py::test_deferred_receive_during_partial_drain"` to the launcher's `targets` array. The additional core selection is run in the PR tree.

```bash
.venv/bin/python -m pytest -q --disable-warnings --tb=short tests/v1/core/test_deferred_block_free.py
# 18 passed in 13.11s
```

### Disabled stores

A read-only connector or a worker still initializing has no store to submit. In the [admission check](experiments/gating_check.py), a finished writer released four blocks, no store existed and the incoming receive needed all four. On `06dbb76cfb`, both Pull and Push waited in both configurations. [The guard](https://github.com/vllm-project/vllm/commit/008d60c669cb6b11eb2552ee114d2858803126ba) uses the same readiness and write-access conditions as store submission. Existing job sources stay protected. All four receives obtained the blocks on the first attempt.

Run this from disposable checkouts of each revision, with `bundle` set to the absolute path of this snapshot. The [test output](results/ownership-008d60c669/gating.txt) shows each request's state.

```bash
probe=tests/v1/kv_connector/unit/offloading_connector/test_gating_check.py
cp "$bundle/experiments/gating_check.py" "$probe"
.venv/bin/python -m pytest -s -q --disable-warnings --tb=short "$probe"
# 06dbb76cfb   4 failed in 16.54s
# 008d60c669   4 passed in 2.96s
```

### Temporary references and parked reservations

The [scheduler traces](results/ownership-008d60c669/reservations.txt) cover two cases on an A100 SXM4 40 GB. In the first, a synchronous CPU load updates preemption tracking. After the GPU cache reset, the read-only connector on `06dbb76cfb` held all four free blocks during admission. On `008d60c669`, the higher-priority NIXL reader received blocks 1–4 immediately.

In the second, the first remote receive shares a cached sliding-window prefix with a pending store. After that step, the previous version had cached a 22-block reservation while recomputation gave 21. With 23 free blocks a later two-block receive waited. The update counts step holds in physical liveness and excludes them from the ownership estimate. The cached and recomputed values both equal 21, so the second receive fits and leaves 21 blocks free.

Copy the revised scheduler tests into a temporary checkout of `06dbb76cfb`. In both trees, run the two named tests using the same Python environment. The prior checkout failed at both reader-status assertions. The new checkout passed.

```bash
.venv/bin/python -m pytest -q --disable-warnings --tb=short \
  tests/v1/kv_connector/unit/offloading_connector/test_scheduler.py::test_read_only_preemption_does_not_block_nixl \
  tests/v1/kv_connector/unit/offloading_connector/test_scheduler.py::test_store_hold_does_not_inflate_parked_swa_reservation
# 06dbb76cfb   2 failed in 18.28s
# 008d60c669   2 passed in 3.94s
```

The [trace probe](experiments/step_hold_check.py) observes the end of each scheduler call. On the newer checkout it also checks nested holds, two distinct owners and early exit by exception. In each disposable checkout, set `bundle` to this snapshot's absolute path.

```bash
probe=tests/v1/kv_connector/unit/offloading_connector/test_step_hold_check.py
cp "$bundle/experiments/step_hold_check.py" "$probe"
# Run only test_trace on the earlier checkout.
.venv/bin/python -m pytest -q -s --disable-warnings --tb=short "$probe" -k test_trace
# Run all three checks on the revised checkout.
.venv/bin/python -m pytest -q -s --disable-warnings --tb=short "$probe"
```

The [full test selection](results/ownership-008d60c669/pytest.txt) passed 1,302 distinct repository cases on [008d60c669](https://github.com/vllm-project/vllm/commit/008d60c669cb6b11eb2552ee114d2858803126ba). The total counts each JUnit class and test name once. It includes 655 scheduler cases, 196 MultiConnector CPU cases, 104 worker and metadata cases, 79 retention cases, 18 deferred-free cases, 241 core and remote-prefill cases, 8 prefix-cache cases and the Qwen cancellation test. The two review regressions are part of the scheduler suite. The earlier Llama event test is reported with the revisions tested. The [16 scheduling traces](results/ownership-008d60c669/waiting-order.txt), four HiSparse cases, four disabled-store controls, two traced repeats and one nested-hold check are separate.

The single-GPU forced-reuse check recorded 39/40 and 40/40 bad backups on [main](results/ownership-008d60c669/cuda-base.json) without and with injected delay. The [PR](results/ownership-008d60c669/cuda-candidate.json) passed all 80 trials, both trees passed the 40 controls, and [20 resumed-writer trials](results/ownership-008d60c669/resume.json) passed on the PR. This is an independent CUDA writer on one device. See the original NIXL runs above for inter-device transfers.

Use the same launcher settings as the partial finish drain check, with `head=008d60c669cb6b11eb2552ee114d2858803126ba`. The 19 allocation cases failed on main and passed on the PR. On the PR, run the following additional selections.

```bash
.venv/bin/python -m pytest -q --disable-warnings --tb=short \
  tests/v1/core/test_single_type_kv_cache_manager.py \
  tests/v1/core/test_kv_cache_utils.py \
  tests/v1/kv_connector/unit/test_remote_prefill_lifecycle.py
# 241 passed in 121.05s (0:02:01)
.venv/bin/python -m pytest -q --disable-warnings --tb=short \
  tests/v1/core/test_prefix_caching.py \
  -k 'can_fit_full_sequence or test_kv_cache_manager_encapsulation_helpers or recycling'
# 8 passed, 314 deselected in 5.58s
```

### Prefix eviction after a store hold

The [review by sohom-cs](https://github.com/vllm-project/vllm/pull/78797#pullrequestreview-6556029050) reported that releasing a held prompt in block-number order could evict its first cached block. In the [fix](https://github.com/vllm-project/vllm/commit/91fe1e3c028aec62c85019f9cbce0f2ea18d6605), the offload scheduler deduplicates sources in first-seen order and the cache manager returns them tail first.

The [allocation probe](experiments/eviction_check.py) uses the real scheduler, MultiConnector, CPU offload scheduler and block pool with a simulated NIXL endpoint. A completed prompt occupies all 16 usable blocks. A separate 65-token lookup can hit all 64 cached tokens. A one-block remote receive then forces exactly one eviction. In each protected tree the receive waits for the store acknowledgement. The main tree admits it immediately. This measures prefix reuse at allocation time.

Each column is the number of initial prompt blocks cached at the high end of the pool. For example, column 8 uses IDs 9–16 followed by 1–8. Cells count consecutive reusable blocks after eviction, out of 16. The [records](results/eviction-91fe1e3c02/layouts.json) include the physical block sequence, initial free queue, victim and hit length for each of the 25 runs.

| Source collection and release | 0 | 1 | 3 | 8 | 15 |
|---|---:|---:|---:|---:|---:|
| Main `61a780da71` | 15 | 15 | 15 | 15 | 15 |
| Prior PR `008d60c669` | 0 | 1 | 3 | 8 | 15 |
| Ordered deduplication alone | 0 | 0 | 0 | 0 | 0 |
| Reversed release alone | 15 | 0 | 2 | 7 | 14 |
| Both changes `91fe1e3c02` | 15 | 15 | 15 | 15 | 15 |

The [two committed cases](results/eviction-91fe1e3c02/pytest.txt) cover columns 0 and 8. Copy the revised scheduler test into a disposable checkout of `008d60c669` and run the same selection there and on `91fe1e3c02`.

```bash
.venv/bin/python -m pytest -q --disable-warnings --tb=short \
  tests/v1/kv_connector/unit/offloading_connector/test_scheduler.py::test_store_hold_preserves_cached_prefix_on_eviction
# 008d60c669   2 failed in 16.51s
# 91fe1e3c02   2 passed in 4.21s
```

For the layout probe, use the same revised scheduler test file in all five disposable trees. For reversed release alone, take only `vllm/v1/core/kv_cache_manager.py` from the fix on top of `008d60c669`. For ordered deduplication alone, take only `vllm/distributed/kv_transfer/kv_connector/v1/offloading/scheduler/scheduler.py` from the fix. Set `bundle` to this snapshot's absolute path and run from each checkout.

```bash
probe=tests/v1/kv_connector/unit/offloading_connector/test_eviction_check.py
cp "$bundle/experiments/eviction_check.py" "$probe"
.venv/bin/python -m pytest -s -q --tb=short --disable-warnings "$probe"
```

On an A100 SXM4 40 GB, the [regression selections](results/eviction-91fe1e3c02/pytest.txt) passed 1,304 distinct repository cases on [91fe1e3c02](https://github.com/vllm-project/vllm/commit/91fe1e3c028aec62c85019f9cbce0f2ea18d6605). Deduplicating JUnit class and test names gives 657 scheduler cases including the two eviction layouts, 196 MultiConnector CPU cases, 104 worker and metadata cases, 79 retention cases, 18 deferred-free cases, 241 core and remote-prefill cases, 8 prefix-cache cases and the Qwen cancellation test. The [16 scheduling traces](results/eviction-91fe1e3c02/waiting-order.txt), HiSparse, disabled-store and nested-hold diagnostics ran separately.

With an independent CUDA writer, [main](results/eviction-91fe1e3c02/cuda-base.json) had 80/80 bad backups under forced reuse and [the PR](results/eviction-91fe1e3c02/cuda-candidate.json) had 0/80. Both passed all 40 controls. All 20 [resumed-writer trials](results/eviction-91fe1e3c02/resume.json) on the PR preserved the backup. The job used Python 3.13.18, PyTorch 2.14.0+cu132, NIXL 1.6.0 and the native wheel from the base commit.

For the full comparison use the same selections as in [Temporary references and parked reservations](#temporary-references-and-parked-reservations), with `base=61a780da7105ca6720080773c1aa3f5762691549` and `head=91fe1e3c028aec62c85019f9cbce0f2ea18d6605`. The 19 allocation cases failed on main and passed on the PR. The eviction test compares the prior and updated PR because the step hold was introduced by this PR.

## How to read the results

- **Single GPU.** [stream_probe.py](experiments/stream_probe.py) takes the destination IDs selected by the NIXL scheduler, then writes the test pattern on an independent CUDA stream. The store runs through the native GPU-to-CPU worker. Each version has six cases, two child orders, five repetitions, and two delay settings. A trial fails byte comparison when `wrong_source_ids` is nonempty. The spare capacity and ordered writer cases are controls. The NIXL library transport is simulated in this probe.
- **Two GPUs.** [pd.py](experiments/pd.py) runs a real TP1 prefill instance P and TP1 decode instance D with NIXL over UCX. D computes X locally, captures the initial KV, finishes or preempts X, receives Y from P, clears only its GPU prefix cache, and revisits X from the CPU cache. For preemption a second request fills the last two blocks. Its next token forces X out, reusing a single tail block immediately. The other 63 blocks spill in the background. After Y receives its destinations, the preempted request is cancelled and its prefix is revisited with a fresh request.
- **Three GPUs.** [ranks.py](experiments/ranks.py) uses TP1 prefill and TP2 decode with NIXL Push. `local` is an experimental host wait on each rank's own overlapping stores on the upstream tree. One side is delayed at a time. For the same Y input, `y_clean_pd` repeats the TP1 → TP2 path without a pending X backup. The two P runs must agree on the complete pages, and the two D ranks check their respective byte ranges. `y_local` uses TP2 even for prefill and is a separate diagnostic. The fourth GPU in the allocation runs a standalone model regression.

In `pd`, verify `transfer_exact` and `y_match` for the incoming data. For the old prefix use `bad_host`, `x_cached`, `x_first` and `x_revisit`. `bad_restore` is measured after the revisit forward. For an exact full-prompt hit the engine recomputes the final token, so this can also change the last page. `pending_at_dispatch` queries the old store event after handling preemptions. It describes a window in which the writer can race a reader. Direct CPU byte comparison establishes whether the race changed the stored result.

The zero-delay runs still include observation hooks. Nonzero `delay_cycles` inserts work only on the old store stream. The delay widens the window and never determines completion. `remote_ms` covers admission to the final token of Y on D, after P has prepared the prompt. The experiment runs upstream first and the candidate second. Neither latency nor failure frequency is an estimate for a typical serving workload.

## Reproduce

Use a Linux host with NVIDIA GPUs, a driver compatible with the selected wheel, Git, Bash, curl, tar, jq, a bootstrap Python, writeable scratch space and access to the public model and wheels. Run from the root of this evidence snapshot. The example packages only Git-tracked sources. Choose `phase=cuda`, `phase=pd` or `phase=ranks` for the one-, two- or four-device launcher respectively.

```bash
set -euo pipefail
bundle=$PWD
phase=pd
trial=$(mktemp -d)
base=ff595acadf72f8c64e1b7355431aab25bb09d2fc
head=cda48c8b31ad59c997eb693f746cced2ba84f39d
git init -q "$trial/repo"
git -C "$trial/repo" fetch --depth=7 --no-tags https://github.com/1ucayu/vllm.git "$head"
git -C "$trial/repo" archive --format=tar.gz --output="$trial/upstream.tar.gz" "$base"
git -C "$trial/repo" diff --name-only "$base" "$head" > "$trial/changed.txt"
git -C "$trial/repo" diff "$base" "$head" > "$trial/change.patch"
mapfile -t changed < "$trial/changed.txt"
git -C "$trial/repo" archive --format=tar.gz --output="$trial/overlay.tar.gz" "$head" -- "${changed[@]}"
jq -n --arg base "$base" --arg candidate "$head" --arg phase "$phase" \
    '{base:$base,candidate:$candidate,phase:$phase}' > "$trial/manifest.json"
cp "$bundle/experiments/run.sh" "$bundle"/experiments/*.py "$trial/"
cd "$trial"
bash run.sh "$trial/output"
```

The launcher creates an isolated environment and two separate source trees. It overlays the changed files on one tree, copies the new regression tests into the upstream tree for the negative controls, and restores the upstream tests for type-check comparison. A failing assertion is expected only for the baseline reproducer. The status tables record phase, actual return code and expected return code.

The single-GPU and TP1 → TP2 runs used the base wheel. The two-GPU TP1 → TP1 run started before that wheel was published and used native extensions from `0b7b826982861f87b93e644d647febc9a176c7d4`, the direct parent of the base. The only intervening source change was in `vllm/v1/worker/gpu/sample/logprob.py`. To match the two-GPU binary version, set `native=0b7b826982861f87b93e644d647febc9a176c7d4` in the launcher in place of `native=$base`. Each source tree imports its own Python files.

The raw JSON records retain the full measured arrays and per-trial token IDs. Test excerpts preserve the failing assertions and pytest summaries. Machine-specific paths, job-routing details and orchestration logs are excluded.
