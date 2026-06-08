#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
audit_dir="$(cd "${script_dir}/.." && pwd)"
repo_root="$(cd "${audit_dir}/.." && pwd)"

toolchain="${GENEJAX_CI_TOOLCHAIN:-mpcdf_image-gpu-gnu_cuda}"
audit_output_dir="${GENEJAX_CI_AUDIT_OUTPUT_DIR:-audit/output/genex-public-audit-config}"
perf_output_dir="${GENEJAX_CI_PERF_OUTPUT_DIR:-audit/output/cuda-performance-audit}"
venv_dir="${GENEJAX_CI_PYTHON_VENV:-audit/build/genejax-perf-python-venv-cuda}"
pip_packages="${GENEJAX_CI_PIP_PACKAGES:-jax[cuda12] cupy-cuda12x netCDF4}"
genex_bin="${GENEJAX_CI_GENEX_BIN:-audit/install/genex-gpu/bin/genex}"
genex_config_dir="${GENEJAX_CI_GENEX_PERF_CONFIG_DIR:-audit/config}"
mesh_levels="${GENEJAX_CI_PERF_MESH_LEVELS:-3}"
n_timesteps="${GENEJAX_CI_PERF_N_TIMESTEPS:-10}"
run_genex="${GENEJAX_CI_PERF_RUN_GENEX:-1}"
consistency_atol="${GENEJAX_CI_PERF_CONSISTENCY_ATOL:-1e-10}"
consistency_rtol="${GENEJAX_CI_PERF_CONSISTENCY_RTOL:-0.0}"
min_genejax_gpu_speedup_vs_cpu="${GENEJAX_CI_PERF_MIN_GENEJAX_GPU_SPEEDUP_VS_CPU:-8.0}"
min_genejax_gpu_speedup_vs_genex_gpu="${GENEJAX_CI_PERF_MIN_GENEJAX_GPU_SPEEDUP_VS_GENEX_GPU:-2.0}"

if [[ "${venv_dir}" != /* ]]; then
  venv_dir="${repo_root}/${venv_dir}"
fi
if [[ "${audit_output_dir}" != /* ]]; then
  audit_output_dir="${repo_root}/${audit_output_dir}"
fi
if [[ "${perf_output_dir}" != /* ]]; then
  perf_output_dir="${repo_root}/${perf_output_dir}"
fi
if [[ "${genex_bin}" != /* ]]; then
  genex_bin="${repo_root}/${genex_bin}"
fi
if [[ "${genex_config_dir}" != /* ]]; then
  genex_config_dir="${repo_root}/${genex_config_dir}"
fi

ensure_module_command() {
  if type module >/dev/null 2>&1; then
    return 0
  fi

  local init_script
  for init_script in /etc/profile.d/modules.sh /etc/profile.d/lmod.sh /usr/share/Modules/init/bash; do
    if [[ -r "${init_script}" ]]; then
      # shellcheck source=/dev/null
      source "${init_script}"
      break
    fi
  done

  type module >/dev/null 2>&1
}

cd "${repo_root}"

if [[ "${GENEJAX_CI_SKIP_MODULE_LOAD:-0}" != "1" ]]; then
  ensure_module_command || {
    echo "The environment module command is not available." >&2
    exit 1
  }
  # shellcheck source=/dev/null
  source "${audit_dir}/confix/load_modules.sh" "${toolchain}"
fi

if [[ ! -f "${venv_dir}/pyvenv.cfg" ]]; then
  python -m venv --system-site-packages "${venv_dir}"
fi

# shellcheck source=/dev/null
source "${venv_dir}/bin/activate"

export PYTHONPATH="${repo_root}/src:${repo_root}/legacy${PYTHONPATH:+:${PYTHONPATH}}"
export JAX_ENABLE_X64="${GENEJAX_CI_JAX_ENABLE_X64:-1}"
export JAX_PLATFORMS="${JAX_PLATFORMS:-cuda}"
export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"
export XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-.55}"

read -r -a pip_package_args <<< "${pip_packages}"
python -m pip install -U "${pip_package_args[@]}"

cuda_wheel_libs="$(
  python - <<'PY'
from pathlib import Path
import site

names = (
    "cublas",
    "cuda_cccl",
    "cuda_cupti",
    "cuda_nvcc",
    "cuda_nvrtc",
    "cuda_runtime",
    "cudnn",
    "cufft",
    "cusolver",
    "cusparse",
    "nccl",
    "nvjitlink",
    "nvshmem",
)
paths = []
for root in site.getsitepackages():
    nvidia = Path(root) / "nvidia"
    for name in names:
        lib_dir = nvidia / name / "lib"
        if lib_dir.is_dir():
            paths.append(str(lib_dir))
print(":".join(paths))
PY
)"
if [[ -n "${cuda_wheel_libs}" ]]; then
  export LD_LIBRARY_PATH="${cuda_wheel_libs}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
fi

python - <<'PY'
import jax

backend = jax.default_backend()
devices = jax.devices()
observed = {backend, *(getattr(device, "platform", "") for device in devices)}
print(f"JAX backend: {backend}")
print("JAX devices: " + ", ".join(str(device) for device in devices))
if observed.isdisjoint({"cuda", "gpu"}):
    raise SystemExit(f"expected CUDA/GPU JAX backend, got {sorted(observed)!r}")
PY

mkdir -p "${perf_output_dir}"

genejax_perf_dir="${perf_output_dir}/genejax-cpu-gpu"
python tools/run_genejax_cpu_gpu_audit.py \
  --reference-dir "${audit_output_dir}" \
  --work-dir "${genejax_perf_dir}" \
  --mesh-levels "${mesh_levels}" \
  --n-timesteps "${n_timesteps}" \
  --atol "${consistency_atol}" \
  --rtol "${consistency_rtol}" \
  --overwrite

genex_perf_report=""
genex_genejax_initial_report=""
genex_genejax_final_report=""
if [[ "${run_genex}" == "1" ]]; then
  if [[ ! -x "${genex_bin}" ]]; then
    echo "GENEX executable not found: ${genex_bin}" >&2
    exit 1
  fi
  genex_perf_dir="${perf_output_dir}/genex-gpu"
  python tools/run_genex_gpu_performance.py \
    --config-dir "${genex_config_dir}" \
    --work-dir "${genex_perf_dir}" \
    --genex-bin "${genex_bin}" \
    --mesh-levels "${mesh_levels}" \
    --n-timesteps "${n_timesteps}" \
    --overwrite
  genex_perf_report="${genex_perf_dir}/genex_gpu_performance.json"

  consistency_dir="${perf_output_dir}/consistency"
  mkdir -p "${consistency_dir}"
  genex_genejax_initial_report="${consistency_dir}/genex_gpu_vs_genejax_gpu_part1.json"
  genex_genejax_final_report="${consistency_dir}/genex_gpu_vs_genejax_gpu_part2.json"
  if ! python tools/compare_genex_genejax_checkpoints.py \
    --genex-run-dir "${genex_perf_dir}" \
    --genejax-run-dir "${genejax_perf_dir}/gpu/run" \
    --part 1 \
    --atol "${consistency_atol}" \
    --rtol "${consistency_rtol}" \
    --output "${genex_genejax_initial_report}"; then
    echo "GENEX GPU vs GeneJAX GPU initial checkpoint consistency failed; report kept for inspection."
  fi
  if ! python tools/compare_genex_genejax_checkpoints.py \
    --genex-run-dir "${genex_perf_dir}" \
    --genejax-run-dir "${genejax_perf_dir}/gpu/run" \
    --part 2 \
    --atol "${consistency_atol}" \
    --rtol "${consistency_rtol}" \
    --output "${genex_genejax_final_report}"; then
    echo "GENEX GPU vs GeneJAX GPU final checkpoint consistency failed; report kept for inspection."
  fi
fi

python - <<'PY' "${perf_output_dir}" "${genejax_perf_dir}/cpu_gpu_audit.json" "${genex_perf_report}" "${genex_genejax_initial_report}" "${genex_genejax_final_report}" "${min_genejax_gpu_speedup_vs_cpu}" "${min_genejax_gpu_speedup_vs_genex_gpu}" "${consistency_atol}" "${consistency_rtol}"
import json
import sys
from pathlib import Path

output_dir = Path(sys.argv[1])
genejax_path = Path(sys.argv[2])
genex_arg = sys.argv[3]
consistency_initial_arg = sys.argv[4]
consistency_final_arg = sys.argv[5]
min_genejax_gpu_speedup_vs_cpu = float(sys.argv[6])
min_genejax_gpu_speedup_vs_genex_gpu = float(sys.argv[7])
consistency_atol = float(sys.argv[8])
consistency_rtol = float(sys.argv[9])
genejax = json.loads(genejax_path.read_text())
genex = json.loads(Path(genex_arg).read_text()) if genex_arg else None
consistency_initial = json.loads(Path(consistency_initial_arg).read_text()) if consistency_initial_arg else None
consistency_final = json.loads(Path(consistency_final_arg).read_text()) if consistency_final_arg else None

def run_timing(report, lane):
    for command in report["commands"]:
        if command.get("lane") == lane and command.get("stage") == "run":
            return command.get("timings", {})
    return {}

cpu = run_timing(genejax, "cpu")
gpu = run_timing(genejax, "gpu")
genejax_gpu_speedup_vs_cpu = (
    cpu.get("advance_total_s") / gpu.get("advance_total_s")
    if cpu.get("advance_total_s") and gpu.get("advance_total_s") else None
)
genex_gpu_avg_step_s = None
genejax_gpu_speedup_vs_genex_gpu_avg_step = None
if genex is not None:
    timings = genex.get("timings", {})
    genex_gpu_avg_step_s = timings.get("summary_avg_step_s") or timings.get("reported_avg_step_s")
    if genex_gpu_avg_step_s and gpu.get("avg_step_s"):
        genejax_gpu_speedup_vs_genex_gpu_avg_step = genex_gpu_avg_step_s / gpu.get("avg_step_s")
consistency_passed = (
    bool(genejax.get("passed"))
    and (consistency_initial is None or bool(consistency_initial.get("passed")))
    and (consistency_final is None or bool(consistency_final.get("passed")))
)
genejax_cpu_speedup_passed = (
    genejax_gpu_speedup_vs_cpu is not None
    and genejax_gpu_speedup_vs_cpu > min_genejax_gpu_speedup_vs_cpu
)
genex_speedup_passed = (
    genex is None
    or (
        genejax_gpu_speedup_vs_genex_gpu_avg_step is not None
        and genejax_gpu_speedup_vs_genex_gpu_avg_step > min_genejax_gpu_speedup_vs_genex_gpu
    )
)
performance_passed = (
    bool(genejax.get("passed"))
    and (genex is None or bool(genex.get("passed")))
    and genejax_cpu_speedup_passed
    and genex_speedup_passed
)
summary = {
    "schema": "genejax.ci.cuda_performance_audit.v1",
    "passed": consistency_passed and performance_passed,
    "performance_passed": performance_passed,
    "consistency_passed": consistency_passed,
    "correctness_tolerance": {"atol": consistency_atol, "rtol": consistency_rtol},
    "performance_guardrails": {
        "min_genejax_gpu_speedup_vs_cpu": min_genejax_gpu_speedup_vs_cpu,
        "min_genejax_gpu_speedup_vs_genex_gpu": min_genejax_gpu_speedup_vs_genex_gpu,
        "genejax_gpu_speedup_vs_cpu_passed": genejax_cpu_speedup_passed,
        "genejax_gpu_speedup_vs_genex_gpu_passed": genex_speedup_passed,
    },
    "genejax_report": str(genejax_path),
    "genex_report": None if genex is None else genex_arg,
    "genex_gpu_vs_genejax_gpu_initial_report": None if consistency_initial is None else consistency_initial_arg,
    "genex_gpu_vs_genejax_gpu_final_report": None if consistency_final is None else consistency_final_arg,
    "n_timesteps": genejax.get("n_timesteps"),
    "mesh_levels": genejax.get("mesh_levels"),
    "genejax_cpu_advance_total_s": cpu.get("advance_total_s"),
    "genejax_gpu_advance_total_s": gpu.get("advance_total_s"),
    "genejax_cpu_avg_step_s": cpu.get("avg_step_s"),
    "genejax_gpu_avg_step_s": gpu.get("avg_step_s"),
    "genejax_gpu_speedup_vs_cpu": genejax_gpu_speedup_vs_cpu,
}
if genex is not None:
    timings = genex.get("timings", {})
    summary.update(
        {
            "genex_gpu_runtime": timings.get("runtime"),
            "genex_gpu_total_s": timings.get("total_s"),
            "genex_gpu_timestep_s": timings.get("timestep_s"),
            "genex_gpu_avg_step_s": genex_gpu_avg_step_s,
            "genejax_gpu_speedup_vs_genex_gpu_avg_step": genejax_gpu_speedup_vs_genex_gpu_avg_step,
        }
    )
if consistency_initial is not None:
    summary["genex_gpu_vs_genejax_gpu_initial_passed"] = bool(consistency_initial.get("passed"))
    summary["genex_gpu_vs_genejax_gpu_initial_time_abs_diff"] = consistency_initial.get("time_abs_diff")
    summary["genex_gpu_vs_genejax_gpu_initial_max_abs"] = {
        name: stats.get("max_abs")
        for name, stats in consistency_initial.get("comparisons", {}).items()
    }
if consistency_final is not None:
    summary["genex_gpu_vs_genejax_gpu_final_passed"] = bool(consistency_final.get("passed"))
    summary["genex_gpu_vs_genejax_gpu_final_time_abs_diff"] = consistency_final.get("time_abs_diff")
    summary["genex_gpu_vs_genejax_gpu_final_max_abs"] = {
        name: stats.get("max_abs")
        for name, stats in consistency_final.get("comparisons", {}).items()
    }
path = output_dir / "cuda_performance_summary.json"
path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
print(json.dumps(summary, indent=2, sort_keys=True))
if not summary["passed"]:
    raise SystemExit(1)
PY
