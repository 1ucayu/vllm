export VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_USE_FLASHINFER_SAMPLER=0
export VLLM_BATCH_INVARIANT=1 UCX_TLS=all UCX_NET_DEVICES=all UCX_MEMTYPE_CACHE=n
for trigger in on_preemption on_compute; do
    for mode in pull push; do
        if [[ "$mode" == pull ]]; then
            order=(draft candidate base)
        else
            order=(base candidate draft)
        fi
        for tree in "${order[@]}"; do
            label="$mode-$trigger-$tree"
            phase "$label" "$tree" 0 720 "$py" "$bundle/pd.py" "$mode" "$trigger" "$tree" "$out/$label.json"
        done
    done
done
if (( failed )); then
    mark check-failures
    exit 1
fi
mark done
