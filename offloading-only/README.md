# Pending stores and peer loads in vLLM #78797

The [offloading-only revision](https://github.com/vllm-project/vllm/commit/1276dac3851a7f9eea3b41b7c4d762f0cb5f0dcd) of [#78797](https://github.com/vllm-project/vllm/pull/78797) uses the existing allocation callback and worker preemption hook. [Sohom Chakraborty](https://github.com/vllm-project/vllm/pull/78797#issuecomment-8226143543) proposed a worker-local wait in #79116. This comparison uses his exact [commit diff](https://github.com/sohom-cs/vllm/commit/0d7014d3c750bff45f21f8c326b8c6685a21b380) on [the same main revision](https://github.com/vllm-project/vllm/commit/76c386031f0301c2d2987a41ac2e3c5164ff8a46). All sources use the wheel built from `76c386031f`.

## TP1 prefill to TP2 decode

One producer can write both decoder shards after receiving one registration. Each trial first transfers Y into a clean decoder, then repeats the transfer while X has a pending CPU backup. The probe compares X on both ranks with the source bytes, checks each incoming shard of Y against the producer, and compares the generated Y tokens with the clean TP1 → TP2 path.

| Revision | Bad backups, normal | Bad backups, one delayed rank | Corrupt shards, one delayed rank | X token mismatches, one delayed rank |
|---|---:|---:|---:|---:|
| [Main](results/tp-base.json) | 0/3 | 6/6 | 372/768 | 1/6 |
| [#79116 patch](results/tp-draft.json) | 0/3 | 6/6 | 372/768 | 1/6 |
| [#78797](results/tp-candidate.json) | 0/3 | 0/6 | 0/768 | 0/6 |

The delayed trials inject 490,000,000 cycles into the store stream on just one decoder rank, alternating the affected rank for three trials each. The first registration send began 349.68–399.98 ms before the last local wait returned with the #79116 patch. With #78797 it began 0.61–0.93 ms after the last return. Timestamps use the same host's monotonic clock. In sample 8, X hit 1,024 cached tokens and the first token changed from 424 to 509 on main and with the local wait. The TP fence kept it at 424. All 27 Y transfers matched the producer and the clean same-topology reference.

## Cost of the local wait

In a separate TP1 → TP1 comparison, the #79116 patch passed all 48 Pull and Push trials. These are medians in milliseconds inside the worker's native `wait` for X's stores, including zero for a sample with no wait. Each cell has six samples. The delayed column adds 210,000,000 cycles to the background store. The raw rows also report handler, dispatch and four-token latency.

| Transfer and store trigger | No injected delay | Delayed store |
|---|---:|---:|
| [Pull, finish](results/local-wait-timing/pull-on_compute-draft.json) | 4.64 | 153.71 |
| [Push, finish](results/local-wait-timing/push-on_compute-draft.json) | 6.44 | 155.69 |
| [Pull, preemption](results/local-wait-timing/pull-on_preemption-draft.json) | 0.00 | 120.88 |
| [Push, preemption](results/local-wait-timing/push-on_preemption-draft.json) | 0.00 | 120.33 |

The normal preemption stores had already completed by dispatch. The hardware was [A100 SXM4 40 GB](results/local-wait-timing/gpu.txt) with Python 3.13.18, PyTorch 2.14.0+cu132, NIXL 1.6.0, Qwen3-0.6B BF16, eager execution, synchronous scheduling and 16-token blocks. The small block pool forces reuse. These are targeted correctness and wait-time measurements.

## Reproduce

Use a vLLM clone with main `76c386031f0301c2d2987a41ac2e3c5164ff8a46`, the [PR commit](https://github.com/vllm-project/vllm/commit/1276dac3851a7f9eea3b41b7c4d762f0cb5f0dcd) and [reference commit](https://github.com/sohom-cs/vllm/commit/0d7014d3c750bff45f21f8c326b8c6685a21b380). Set `checkout` to the clone and `bundle` to this directory. On a four-GPU Linux host, [prepare.sh](experiments/prepare.sh) builds the source overlays using temporary indexes. The [runner](experiments/run.sh) creates an isolated environment and runs the [Pull and Push probe](experiments/pd.py), [TP probe](experiments/ranks.py) and tests. The TP probe uses the first three GPUs. The one-to-one probes use the first two.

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
