# TP1 prefill to TP2 decode with NIXL Push

The decoder dispatch step took **5.55 ms longer** at the median across 40 matched prompt pairs. The longer of the two ranks' combined wait and barrier times had a median of **5.95 ms**. The small block pool forces a conflict. Request Y needs GPU blocks that both ranks have queued for request X's CPU backup. [Review request](https://github.com/vllm-project/vllm/pull/78797#discussion_r5113003138)

## Timing

All times are milliseconds, reported as median / p95. The last column summarizes 40 paired differences. For each prompt pair, I subtracted the main time from the PR time before taking percentiles.

| Decoder timing | Main | PR | Paired difference |
|---|---:|---:|---:|
| Dispatch step with a queued store | 2.65 / 3.37 | 8.52 / 10.09 | +5.55 / +7.56 |
| Clean dispatch step | 1.72 / 2.50 | 1.73 / 2.45 | +0.05 / +0.71 |
| Slowest worker's `handle_preemptions` | 0.78 / 1.12 | 6.50 / 7.27 | +5.59 / +6.60 |
| Time to first Y token | 101.62 / 115.68 | 109.51 / 116.19 | +7.97 / +21.53 |
| Time to all four Y tokens | 208.91 / 228.04 | 216.55 / 244.02 | +8.90 / +40.99 |

The first 20 pairs ran main first and the last 20 ran the PR first. The median step differences in those two groups were +5.23 and +6.04 ms. In each trial the clean step transfers the same Y into an empty decoder before queuing any store for X.

### Time spent in the fence

| Decoder rank | Store wait | TP barrier | Wait + barrier |
|---|---:|---:|---:|
| 0 | 4.08 / 5.30 | 1.61 / 3.39 | 5.67 / 6.34 |
| 1 | 5.45 / 6.13 | 0.49 / 0.71 | 5.92 / 6.77 |

Each sum uses the two durations on the same rank in the same trial. The two ranks execute concurrently. Taking the larger sum in each trial gives 5.95 / 6.77 ms (median / p95). Including the code between the two calls gives 5.96 / 6.77 ms. The span from the earliest wait entry to the last barrier return across both ranks was 5.97 / 6.79 ms. Main used a compute-stream fence alone for these stores. [Timed code](https://github.com/vllm-project/vllm/blob/8c0848cdc41fc559f272e1e1452d6e9f60911cec/vllm/distributed/kv_transfer/kv_connector/v1/offloading/worker.py#L334-L342) · [Measurement hooks](tp_cost.py#L26-L110)

### Step boundary

The driver timed the first `LLMEngine.step()` on the decoder after enqueueing Y. This step dispatches the remote receive. Each trial checks that both ranks entered and returned from the worker handler during this call. The first-token and four-token timers start at the same point and stop when the decoder returns the corresponding output. They include later polls and compute. Prefill, enqueueing, reference snapshots and verification are outside these intervals. The clock is `time.monotonic_ns()` on a single node. [Step timer](tp_cost.py#L113-L161)

## Workload and checks

- [Main `3a5cc38a7b`](https://github.com/vllm-project/vllm/commit/3a5cc38a7b0b9ef7c17dc670ca186c3c651c1373) is the second parent of [PR `8c0848cdc4`](https://github.com/vllm-project/vllm/commit/8c0848cdc41fc559f272e1e1452d6e9f60911cec). Both used the native wheel built from this exact main revision, with the corresponding source tree first on `PYTHONPATH`. [Manifest](manifest.json) · [Native wheel](results/wheel.txt)
- Timing used three A100 SXM4 40 GB GPUs on one node. GPU 0 ran prefill, and GPUs 1 and 2 ran decode. Both runs used Python 3.13.18, PyTorch 2.14.0+cu132 and NIXL 1.6.0. [Devices](results/gpu.txt) · [Packages](results/freeze.txt)
- Qwen3-0.6B BF16 at `c1899de289a04d12100db370d81485cdf75e47ca`, greedy sampling, eager execution, synchronous scheduling, batch invariance, 16-token pages, 67 decoder blocks, `on_compute` stores and no injected delay. [Engine configuration](../experiments/pd.py#L24-L81)
- Each of the four launches ran an initial warmup followed by three full warmup trials and 20 measured trials. Warmup rows are marked in the raw files and excluded from statistics. Samples 0–19 ran in main → PR order and 20–39 in PR → main order. The same sample ID generates identical X and Y token IDs on both revisions. The p95 is the nearest-rank percentile. [Trial loop](tp_cost.py#L163-L255) · [Analysis](analyze.py)
- Each trial transfers Y (1,009 tokens) into a clean decoder and repeats the transfer after X (1,025 tokens) has finished with a queued GPU-to-CPU store. The receiver reuses 62 of X's 64 stored blocks on each rank. The probe checks Y's 63 full pages per rank and its four output tokens against a clean transfer. It then drops the GPU prefix cache, checks the 1,024-token CPU hit, compares the restored X pages on both ranks and checks the first X token.

At dispatch, all 40 main trials had an active store on overlapping blocks, compared with 0/40 PR trials. On the PR the first registration send followed the last local wait by at least 0.49 ms. Both revisions preserved all 5,120 stored shards, all restored bytes and X's first token across the 40 no-delay trials. The incoming pages and four Y tokens matched the clean TP1 → TP2 reference on both revisions.

## Reproduce

From this directory, use a vLLM checkout with the commits in `manifest.json`. Choose new, absolute directories for `bundle` and `out`. The run script uses Bash on a Linux CUDA host, `curl`, a bootstrap Python and at least three GPUs. It creates an isolated environment and downloads the model and the native wheel. The final two phases run worker, scheduler and model regressions after timing.

```bash
git -C "$checkout" fetch --no-tags https://github.com/1ucayu/vllm.git 8c0848cdc41fc559f272e1e1452d6e9f60911cec
bash prepare.sh "$checkout" "$bundle"
(cd "$bundle" && bash run.sh "$out")
python analyze.py "$out"
```

Run `python analyze.py` in this directory to validate the saved trials and regenerate the [summary](results/summary.json) using just the Python standard library.

| Trial order | Samples | Main | PR |
|---|---|---|---|
| Main → PR | 0–19 | [Base 0](results/base-0.jsonl) | [Candidate 0](results/candidate-0.jsonl) |
| PR → main | 20–39 | [Base 1](results/base-1.jsonl) | [Candidate 1](results/candidate-1.jsonl) |

[Phase times](results/stages.tsv) · [Exit codes](results/status.tsv) · [Test output](results/pytest.txt)
