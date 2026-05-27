if(NOT DEFINED GENEJAX_AUDIT_DIR)
  message(FATAL_ERROR "GENEJAX_AUDIT_DIR is required")
endif()
if(NOT DEFINED GENEJAX_REPO_ROOT)
  message(FATAL_ERROR "GENEJAX_REPO_ROOT is required")
endif()
if(NOT DEFINED GENEJAX_BUILD_DIR)
  message(FATAL_ERROR "GENEJAX_BUILD_DIR is required")
endif()

set(_source_dir "${GENEJAX_AUDIT_DIR}/genex-public")
set(_overlay_dir "${GENEJAX_BUILD_DIR}/_genejax_audit_overlays/genex-public")
set(_stamp "${_overlay_dir}/.genejax_overlay_signature")
set(_direct_solver_patch "${GENEJAX_REPO_ROOT}/cmake/genex_parallax_direct_solver.patch")
set(_mms_trace_patch "${GENEJAX_REPO_ROOT}/cmake/genex_mms_rk4_trace_env.patch")
set(_reax_flags_patch "${GENEJAX_REPO_ROOT}/cmake/genex_reax_flags_include.patch")

foreach(_path IN ITEMS
    "${_source_dir}"
    "${_direct_solver_patch}"
    "${_mms_trace_patch}"
    "${_reax_flags_patch}")
  if(NOT EXISTS "${_path}")
    message(FATAL_ERROR "Missing GENEX audit overlay input: ${_path}")
  endif()
endforeach()

file(SHA256 "${_direct_solver_patch}" _direct_solver_sha)
file(SHA256 "${_mms_trace_patch}" _mms_trace_sha)
file(SHA256 "${_reax_flags_patch}" _reax_flags_sha)
set(_signature
  "source=${_source_dir}\n"
  "direct=${_direct_solver_sha}\n"
  "mms_trace=${_mms_trace_sha}\n"
  "reax_flags=${_reax_flags_sha}\n")

if(EXISTS "${_stamp}")
  file(READ "${_stamp}" _existing_signature)
  if(_existing_signature STREQUAL _signature)
    message(STATUS "Using GENEX audit overlay: ${_overlay_dir}")
    return()
  endif()
endif()

file(REMOVE_RECURSE "${_overlay_dir}")
file(MAKE_DIRECTORY "${_overlay_dir}")
file(COPY "${_source_dir}/" DESTINATION "${_overlay_dir}")

foreach(_git_path IN ITEMS
    "${_overlay_dir}/.git"
    "${_overlay_dir}/confix/.git"
    "${_overlay_dir}/parallax/.git"
    "${_overlay_dir}/parallax/confix/.git"
    "${_overlay_dir}/reax/.git"
    "${_overlay_dir}/reax/confix/.git"
    "${_overlay_dir}/reax/parallax/.git"
    "${_overlay_dir}/reax/parallax/confix/.git")
  if(EXISTS "${_git_path}")
    file(REMOVE_RECURSE "${_git_path}")
  endif()
endforeach()

function(_genejax_apply_overlay_patch patch_file working_dir marker_file marker)
  if(EXISTS "${marker_file}")
    file(READ "${marker_file}" _marker_source)
    string(FIND "${_marker_source}" "${marker}" _marker_index)
    if(NOT _marker_index EQUAL -1)
      return()
    endif()
  endif()

  execute_process(
    COMMAND patch --no-backup-if-mismatch -p1 -i "${patch_file}"
    WORKING_DIRECTORY "${working_dir}"
    RESULT_VARIABLE _apply_result
    OUTPUT_VARIABLE _apply_output
    ERROR_VARIABLE _apply_error
  )
  if(NOT _apply_result EQUAL 0)
    message(FATAL_ERROR
      "Failed to apply ${patch_file}\n"
      "${_apply_output}\n${_apply_error}"
    )
  endif()
endfunction()

_genejax_apply_overlay_patch(
  "${_direct_solver_patch}"
  "${_overlay_dir}"
  "${_overlay_dir}/src/mesh/mesh_5d_s.f90"
  "GENEJAX audit: force the CPU PARALLAX path through the direct solver")
_genejax_apply_overlay_patch(
  "${_mms_trace_patch}"
  "${_overlay_dir}"
  "${_overlay_dir}/cmake/python/genex_prebuilder/create_slurm_script.py"
  "PARALLAX_TRACE_INTEGRATOR")
_genejax_apply_overlay_patch(
  "${_reax_flags_patch}"
  "${_overlay_dir}"
  "${_overlay_dir}/reax/CMakeLists.txt"
  [=[if(NOT COMMAND ${REAX_SET_FLAGS_FUNCTION})]=])

file(WRITE "${_stamp}" "${_signature}")
message(STATUS "Prepared GENEX audit overlay: ${_overlay_dir}")
