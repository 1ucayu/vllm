unit=tests/v1/kv_connector/unit
suite="$unit/offloading_connector"
multi="$unit/test_multi_connector.py"
test_cmd=("$py" -m pytest -q --tb=short --disable-warnings)
export PYTHONHASHSEED=17 VLLM_USE_FLASHINFER_SAMPLER=0
phase non-scheduler candidate 0 1220 "${test_cmd[@]}" "$suite" --ignore="$suite/test_scheduler.py" --junitxml="$out/non-scheduler.xml"
phase core candidate 0 650 "${test_cmd[@]}" tests/v1/core/test_deferred_block_free.py tests/v1/kv_connector/unit/test_remote_prefill_lifecycle.py tests/v1/core/test_prefix_caching.py -k 'deferred_block_free or remote_prefill_lifecycle or hybrid_eviction or can_fit_full_sequence' --junitxml="$out/core.xml"
phase scheduler candidate 0 1250 "${test_cmd[@]}" "$suite/test_scheduler.py" --junitxml="$out/scheduler.xml"
phase backends candidate 0 1500 "${test_cmd[@]}" tests/v1/kv_offload/test_base.py tests/v1/kv_offload/cpu/test_worker.py tests/v1/kv_offload/fs/test_fs_manager.py tests/v1/kv_offload/fs/test_fs_worker.py tests/v1/kv_offload/cpu/test_retention.py tests/v1/kv_offload/tiering/test_tiering_offloading.py --junitxml="$out/backends.xml"
if (( failed )); then
    mark check-failures
    exit 1
fi
mark done
