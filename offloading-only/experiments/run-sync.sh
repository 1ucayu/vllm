#!/usr/bin/env bash
# Singularity entry point. One clean upstream tree, one candidate, identical wheels.
set -euo pipefail
bundle=$(pwd -P)
out="$1"
mkdir -p "$out"
out=$(cd "$out" && pwd -P)
exec > >(tee -a "$out/runner.log") 2>&1
stage=setup
record_prefix=
mark() {
    stage=$1
    printf '%s\t%s\n' "$(date -u +%FT%TZ)" "$stage" | tee -a "$out/${record_prefix}stages.tsv"
}
finish() {
    local rc=$?
    printf '%s\t%s\t%s\n' "$(date -u +%FT%TZ)" "$stage" "$rc" > "$out/exit.tsv"
}
trap finish EXIT
mark device
cp "$bundle/manifest.json" "$bundle/changed.txt" "$bundle/change.patch" "$out/"
nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv | tee "$out/gpu.txt"
nvidia-smi topo -m > "$out/topology.txt"
scratch=/tmp
if [[ -d /scratch && -w /scratch ]]; then
    scratch=/scratch
fi
run=$(mktemp -d "$scratch/vllm76091.XXXXXXXX")
export UV_CACHE_DIR="$run/uv-cache" UV_PYTHON_INSTALL_DIR="$run/python"
export HF_HOME="$run/hf" TRITON_CACHE_DIR="$run/triton" XDG_CACHE_HOME="$run/cache"
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 HF_HUB_DISABLE_TELEMETRY=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_TARGET_DEVICE=cuda
export HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=150
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 MAX_JOBS=4 NVCC_THREADS=1
export UV_HTTP_TIMEOUT=240 UV_HTTP_RETRIES=4 PYTHONUNBUFFERED=1
mkdir -p "$run"/{base,candidate,tools}
mark source
for tree in base candidate; do
    tar xzf "$bundle/upstream.tar.gz" -C "$run/$tree"
done
tar xzf "$bundle/overlay.tar.gz" -C "$run/candidate"

cd "$run"
mark uv
boot=$(command -v python || command -v python3)
url='https://files.pythonhosted.org/packages/a7/96/b45e5b4fe983d24d331b0466184ac7047d2498e666731606322408f5cf09/uv-0.13.12-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl'
curl -fsSL --retry 3 --max-time 180 "$url" -o "$run/uv.whl"
"$boot" - <<'PY'
import shutil
import zipfile
from pathlib import Path
with zipfile.ZipFile('uv.whl') as z:
    (binary,) = [p for p in z.namelist() if p.endswith('/uv')]
    with z.open(binary) as source, open('tools/uv','wb') as dest:
        shutil.copyfileobj(source, dest)
Path('tools/uv').chmod(0o755)
PY
export PATH="$run/tools:$PATH"
uv --version
uv venv --python 3.13 "$run/.venv"
py="$run/.venv/bin/python"
export PATH="$run/.venv/bin:$PATH"
"$py" -V
base=$("$py" -c 'import json,sys; print(json.load(open(sys.argv[1]))["base"])' "$bundle/manifest.json")
experiment=$("$py" -c 'import json,sys; print(json.load(open(sys.argv[1]))["phase"])' "$bundle/manifest.json")
mark wheel
native=$base
if ! curl -fsSL --retry 2 "https://wheels.vllm.ai/$native/vllm/" -o listing.html; then
    native=49130c548905a096cc70e91a16de356e1ac4b834
    curl -fsSL --retry 3 "https://wheels.vllm.ai/$native/vllm/" -o listing.html
fi
echo "$native" > "$out/native.txt"
echo "Native revision $native, source revision $base"
wheel=$("$py" - "$native" <<'PY'
import re, sys
from pathlib import Path
from urllib.parse import urljoin
commit=sys.argv[1]
listing=Path("listing.html").read_text()
assert commit in listing
(href,) = re.findall(r'href="([^"]*x86_64\.whl)"',listing)
print(urljoin(f"https://wheels.vllm.ai/{commit}/vllm/",href))
PY
)
printf '%s\n' "$wheel" > "$out/wheel.txt"
uv pip install --python "$py" --torch-backend=cu132 "$wheel" 'torch==2.14.0' \
    'pytest==9.2.0' 'pytest-asyncio==1.4.0' pytest-timeout 'scipy==1.18.1' \
    'tblib==3.1.0' pyarrow ninja 'ruff==0.17.2' 'ty==1.1.0' 'nixl-cu13==1.6.0'
uv pip install --python "$py" --no-deps 'nixl==1.6.0'
uv pip freeze --python "$py" > "$out/freeze.txt"
mark native
"$py" - "$native" <<'PY'
import sys
from importlib import metadata
from pathlib import Path
dist=metadata.distribution("vllm")
assert sys.argv[1][:9] in dist.version, dist.version
root=Path(dist.locate_file("vllm")).resolve()
for f in root.rglob("*"):
    if f.is_file() and "__pycache__" not in f.parts:
        for name in ("base","candidate"):
            dst=Path(name)/"vllm"/f.relative_to(root)
            if not dst.exists():
                dst.parent.mkdir(exist_ok=True,parents=True)
                dst.symlink_to(f)
import torch
print("torch",torch.__version__,"CUDA",torch.version.cuda)
assert torch.cuda.is_available()
print("GPUs",torch.cuda.device_count(),torch.cuda.get_device_properties(0))
PY
for tree in base candidate; do
    (cd "$run/$tree"
     PYTHONPATH="$run/$tree" "$py" - "$tree" <<'PY'
import sys
from pathlib import Path
from vllm.distributed.kv_transfer.kv_connector.v1 import multi_connector, offloading_connector
for m in (multi_connector,offloading_connector):
    print(sys.argv[1], m.__file__)
    assert Path(m.__file__).resolve().is_relative_to(Path.cwd())
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import OffloadingConnectorMetadata
assert not hasattr(multi_connector.MultiConnector, "protect_pending_stores")
has_fix="jobs_to_wait" in OffloadingConnectorMetadata.__dataclass_fields__
assert has_fix == (sys.argv[1]!="base")
PY
    )
done
failed=0
phase() {
    local label=$1 tree=$2 expected=$3 seconds=$4
    shift 4
    mark "$label"
    local rc=0
    (cd "$run/$tree"
     export PYTHONPATH="$run/$tree"
     if [[ $experiment == ranks ]]; then
         export PYTHONPATH="$run/$tree:$bundle"
     fi
     timeout --kill-after=25s "$seconds" "$@") > "$out/$label.log" 2>&1 || rc=$?
    tail -12 "$out/$label.log"
    printf '%s\t%s\t%s\n' "$label" "$rc" "$expected" >> "$out/${record_prefix}status.tsv"
    if [[ $rc != "$expected" ]]; then
        failed=1
    fi
}
mark prefetch
"$py" - <<'PY'
from pathlib import Path
from huggingface_hub import snapshot_download
snapshot_download("facebook/opt-125m", allow_patterns=["*.json", "merges.txt"])
snapshot = snapshot_download("Qwen/Qwen3-0.6B", revision="c1899de289a04d12100db370d81485cdf75e47ca")
assert (Path(snapshot)/"config.json").is_file() and list(Path(snapshot).glob("*.safetensors"))
Path("model-path").write_text(snapshot)
PY
export KV76091_MODEL
KV76091_MODEL=$(cat "$run/model-path")
export HF_HUB_OFFLINE=1
export VLLM_USE_FLASHINFER_SAMPLER=0 PYTHONHASHSEED=17
IFS=',' read -ra devices <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
[[ ${#devices[@]} -ge 4 ]]
check_merge() {
    local record_prefix=check- failed=0
    export CUDA_VISIBLE_DEVICES="${devices[3]}"
    unit=tests/v1/kv_connector/unit
    suite="$unit/offloading_connector"
    multi="$unit/test_multi_connector.py"
    test_cmd=("$py" -m pytest -q --tb=short --disable-warnings)
    phase focused candidate 0 490 "${test_cmd[@]}" \
      "$suite/test_scheduler.py::test_chunk_keys_matches_make_offload_key_for_nonzero_group" \
      "$suite/test_scheduler.py::test_scheduler_misses_cpu_fast_paths" \
      "$suite/test_scheduler.py::test_same_step_finished_requests_preserve_insertion_order" \
      "$suite/test_unordered_load_traffic.py" \
      "$multi::test_peer_load_waits_only_for_the_store_it_overlaps" \
      "$multi::test_peer_load_keeps_hybrid_eviction_order" \
      "$multi::test_cpu_offload_split_load_flushes_peer_suffix_and_resumes" \
      "$multi::test_cpu_offload_split_load_flushes_store_reused_only_by_peer_prefix" \
      "$suite/test_worker.py::test_peer_load_fences_all_tp_ranks_before_registration" \
      "$suite/test_worker.py::test_failed_store_is_dropped_and_still_completes" \
      --junitxml="$out/focused.xml"
    cp "$bundle/lifecycle.py" "$run/candidate/$suite/test_lifecycle.py"
    cp "$bundle/deferred.py" "$run/candidate/$suite/test_deferred.py"
    phase probes candidate 0 360 "${test_cmd[@]}" -s "$suite/test_lifecycle.py" "$suite/test_deferred.py" --junitxml="$out/probes.xml"
    rm "$run/candidate/$suite/test_lifecycle.py" "$run/candidate/$suite/test_deferred.py"
    mapfile -t changed < <(grep '\.py$' "$bundle/changed.txt")
    phase lint candidate 0 90 ruff check "${changed[@]}"
    phase format candidate 0 90 ruff format --check --diff "${changed[@]}"
    phase types candidate 0 240 ty check --output-format concise "${changed[@]}"
    phase model candidate 0 440 "${test_cmd[@]}" "$multi::test_queued_store_survives_peer_admission_and_cancellation" --junitxml="$out/model.xml"
    phase cuda-candidate candidate 0 490 "$py" "$bundle/stream_probe.py" candidate "$out/cuda-candidate.json"
    [[ $failed == 0 ]]
}
check_merge &
checks_pid=$!
export VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_BATCH_INVARIANT=1 UCX_TLS=all UCX_NET_DEVICES=all UCX_MEMTYPE_CACHE=n
for tree in candidate base; do
    phase "tp-$tree" "$tree" 0 710 "$py" "$bundle/ranks.py" "$tree" "$out/tp-$tree.json"
done
wait "$checks_pid" || failed=1
pair() {
    local record_prefix="$1-" mode="$1" trigger tree label failed=0
    export CUDA_VISIBLE_DEVICES="$2"
    for trigger in on_compute on_preemption; do
        if [[ $trigger == on_compute ]]; then
            order=(candidate base)
        else
            order=(base candidate)
        fi
        for tree in "${order[@]}"; do
            label="$mode-$trigger-$tree"
            phase "$label" "$tree" 0 720 "$py" "$bundle/pd.py" "$mode" "$trigger" "$tree" "$out/$label.json"
        done
    done
    [[ $failed == 0 ]]
}
pair pull "${devices[0]},${devices[1]}" &
pull_pid=$!
pair push "${devices[2]},${devices[3]}" &
push_pid=$!
wait "$pull_pid" || failed=1
wait "$push_pid" || failed=1
if (( failed )); then
    mark check-failures
    exit 1
fi
mark done
