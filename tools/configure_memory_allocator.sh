#!/bin/bash
# Source before starting JAX. Policies must not inherit conflicting flags.
unset XLA_CLIENT_MEM_FRACTION TF_FORCE_UNIFIED_MEMORY
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.90
export XLA_PYTHON_CLIENT_PREALLOCATE=true XLA_PYTHON_CLIENT_ALLOCATOR=default
case "${GENEJAX_MEMORY_ALLOCATOR:-default}" in
    default)
        genejax_hbm_fraction="${GENEJAX_HBM_FRACTION:-0.90}"
        if ! awk -v f="$genejax_hbm_fraction" 'BEGIN {exit !(f ~ /^[0-9]+([.][0-9]+)?$/ && f > 0 && f <= 0.97)}'; then
            echo 'GENEJAX_HBM_FRACTION must be >0 and <=0.97' >&2
            return 2
        fi
        export XLA_PYTHON_CLIENT_MEM_FRACTION="$genejax_hbm_fraction"
        unset genejax_hbm_fraction
        ;;
    platform)
        export XLA_PYTHON_CLIENT_ALLOCATOR=platform XLA_PYTHON_CLIENT_PREALLOCATE=false
        ;;
    unified)
        if [[ "${GENEJAX_LSRK_RESIDUAL_STORAGE:-device}" == hbm ]]; then
            echo 'hbm residual storage requires a non-unified device allocator' >&2
            return 2
        fi
        if [[ "${GENEJAX_MEMORY_MODE:-bounded}" != minimum ]]; then
            echo 'unified allocator requires GENEJAX_MEMORY_MODE=minimum' >&2
            return 2
        fi
        genejax_fraction="${GENEJAX_UNIFIED_MEMORY_FRACTION:-2.0}"
        if ! awk -v f="$genejax_fraction" 'BEGIN {exit !(f ~ /^[0-9]+([.][0-9]+)?$/ && f > 1 && f <= 2)}'; then
            echo 'GENEJAX_UNIFIED_MEMORY_FRACTION must be >1 and <=2' >&2
            return 2
        fi
        export XLA_PYTHON_CLIENT_ALLOCATOR=bfc XLA_PYTHON_CLIENT_PREALLOCATE=false
        export XLA_PYTHON_CLIENT_MEM_FRACTION="$genejax_fraction" TF_FORCE_UNIFIED_MEMORY=true
        unset genejax_fraction
        ;;
    *)
        echo 'GENEJAX_MEMORY_ALLOCATOR must be default, platform or unified' >&2
        return 2
        ;;
esac
