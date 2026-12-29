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
git -C "$trial/repo" fetch --depth=2 --no-tags https://github.com/1ucayu/vllm.git "$head"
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
