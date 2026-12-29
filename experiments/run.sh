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
mkdir -p "$run/base" "$run/candidate" "$run/tools"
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
    # The immediate parent has identical native code and build inputs.
    native=0b7b826982861f87b93e644d647febc9a176c7d4
    curl -fsSL --retry 3 "https://wheels.vllm.ai/$native/vllm/" -o listing.html
fi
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
has_fix=hasattr(multi_connector.MultiConnector,"protect_pending_stores")
assert has_fix == (sys.argv[1]=="candidate")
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
unit=tests/v1/kv_connector/unit
regression="$unit/offloading_connector/test_scheduler.py::test_nixl_cannot_overwrite_a_pending_store"
test_cmd=("$py" -m pytest -q --disable-warnings --tb=short)
if [[ $experiment == cuda ]]; then
    mark test-models
    "$py" - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download("facebook/opt-125m", allow_patterns=["*.json", "merges.txt"])
snapshot_download("Qwen/Qwen3-0.6B", revision="c1899de289a04d12100db370d81485cdf75e47ca")
PY
    targets=(
        "$regression"
        "$unit/test_multi_connector.py::test_unordered_split_load_waits_for_pending_store"
        "$unit/test_multi_connector.py::test_unordered_receive_cannot_take_a_queued_store_source"
    )
    # The baseline must run the very same regression test.
    for path in "$unit/offloading_connector/test_scheduler.py" "$unit/test_multi_connector.py"; do
        cp "$run/base/$path" "$run/${path##*/}"
        cp "$run/candidate/$path" "$run/base/$path"
    done
    phase before base 1 510 "${test_cmd[@]}" "${targets[@]}" --junitxml="$out/before.xml"
    for path in "$unit/offloading_connector/test_scheduler.py" "$unit/test_multi_connector.py"; do
        cp "$run/${path##*/}" "$run/base/$path"
    done
    phase after candidate 0 510 "${test_cmd[@]}" "${targets[@]}" --junitxml="$out/after.xml"
    phase ranges candidate 0 420 "${test_cmd[@]}" "$unit/test_multi_connector.py" \
        -k 'cpu_offload or unordered_split_load' --junitxml="$out/ranges.xml"
    for tree in base candidate; do
        phase "cuda-$tree" "$tree" 0 480 "$py" "$bundle/stream_probe.py" "$tree" "$out/cuda-$tree.json"
    done
    phase worker candidate 0 900 "${test_cmd[@]}" \
        "$unit/offloading_connector/test_worker.py" \
        "$unit/offloading_connector/test_preemption_offload.py" \
        "$unit/offloading_connector/test_worker_metadata.py" \
        --junitxml="$out/worker.xml"
    phase multi candidate 0 650 "${test_cmd[@]}" "$unit/test_multi_connector.py" \
        -m cpu_test --junitxml="$out/multi.xml"
    phase scheduler candidate 0 1300 "${test_cmd[@]}" "$unit/offloading_connector/test_scheduler.py" \
        --junitxml="$out/scheduler.xml"
elif [[ $experiment == pd || $experiment == ranks ]]; then
    export VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_USE_FLASHINFER_SAMPLER=0
    export VLLM_BATCH_INVARIANT=1 UCX_TLS=all UCX_NET_DEVICES=all UCX_MEMTYPE_CACHE=n
    mark prefetch
    "$py" - <<'PY'
from pathlib import Path
from huggingface_hub import snapshot_download
path = snapshot_download("Qwen/Qwen3-0.6B", revision="c1899de289a04d12100db370d81485cdf75e47ca")
assert (Path(path)/"config.json").is_file() and list(Path(path).glob("*.safetensors"))
Path("model-path").write_text(path)
PY
    export KV76091_MODEL
    KV76091_MODEL=$(cat "$run/model-path")
    export HF_HUB_OFFLINE=1
fi
if [[ $experiment == pd ]]; then
    for mode in pull push; do
        for trigger in on_compute on_preemption; do
            for tree in base candidate; do
                label="$mode-$trigger-$tree"
                phase "$label" "$tree" 0 480 "$py" "$bundle/pd.py" "$mode" "$trigger" "$tree" "$out/$label.json"
            done
        done
    done
elif [[ $experiment == ranks ]]; then
    IFS=',' read -ra devices <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
    [[ ${#devices[@]} -ge 4 ]]
    # The independent single-GPU runner test can use the fourth card.
    runner_test() {
        local record_prefix=model-
        local path="$unit/test_multi_connector.py"
        local target="$unit/test_multi_connector.py::test_unordered_receive_cannot_take_a_queued_store_source"
        export CUDA_VISIBLE_DEVICES="${devices[3]}"
        cp "$run/base/$path" "$run/pristine_multi.py"
        cp "$run/candidate/$path" "$run/base/$path"
        phase model-before base 1 290 "${test_cmd[@]}" "$target" --junitxml="$out/model-before.xml"
        cp "$run/pristine_multi.py" "$run/base/$path"
        phase model-after candidate 0 290 "${test_cmd[@]}" "$target" --junitxml="$out/model-after.xml"
        [[ $failed == 0 ]]
    }
    runner_test &
    runner_pid=$!
    for policy in base local candidate; do
        tree=base
        if [[ $policy == candidate ]]; then tree=candidate; fi
        phase "tp-$policy" "$tree" 0 600 "$py" "$bundle/ranks.py" "$policy" "$out/tp-$policy.json"
    done
    if ! wait "$runner_pid"; then failed=1; fi
fi
mapfile -t paths < <(grep '\.py$' "$bundle/changed.txt")
phase lint candidate 0 90 ruff check "${paths[@]}"
phase format candidate 0 90 ruff format --check --diff "${paths[@]}"
mapfile -t production < <(grep '^vllm/.*\.py$' "$bundle/changed.txt")
phase types candidate 0 240 ty check --output-format concise "${production[@]}"
mark test-types
for tree in base candidate; do
    rc=0
    (cd "$run/$tree"
     ty check --output-format concise "${paths[@]}") > "$out/ty-$tree.log" 2>&1 || rc=$?
    printf '%s\t%s\n' "$tree" "$rc" >> "$out/ty-codes.tsv"
    if (( rc > 1 )); then failed=1; fi
    sed -E 's/:[0-9]+:[0-9]+: /: /' "$out/ty-$tree.log" > "$run/ty-$tree.norm"
done
if ! diff -u "$run/ty-base.norm" "$run/ty-candidate.norm" > "$out/test-types.diff"; then
    failed=1
fi
if (( failed )); then
    mark check-failures
    exit 1
fi
mark done
