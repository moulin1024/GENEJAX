# Configure GENEX superbuild audit hooks.
#
# GENEX owns FetchContent population in the current superbuild layout.  This
# file intentionally does not override PARALLAX/REAX/PAccX/PIM source
# directories: dependencies must be populated first, then project-specific
# hooks patch the fetched source trees when those projects start configuring.

get_filename_component(_GENEJAX_AUDIT_DIR "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
get_filename_component(_GENEJAX_REPO_ROOT "${_GENEJAX_AUDIT_DIR}/.." ABSOLUTE)
set(_GENEJAX_AUDIT_DIR "${_GENEJAX_AUDIT_DIR}" CACHE INTERNAL "genejax audit checkout root")

set(_GENEJAX_AUDIT_CONFIX_CMAKE_DIR "${_GENEJAX_AUDIT_DIR}/confix/cmake" CACHE INTERNAL "")
set(_GENEJAX_AUDIT_PARALLAX_PATCH "${_GENEJAX_REPO_ROOT}/cmake/parallax_rk4_trace.patch" CACHE INTERNAL "")
set(_GENEJAX_AUDIT_PARALLAX_PROJECT_HOOK "${_GENEJAX_AUDIT_DIR}/cmake/parallax_project_hook.cmake" CACHE INTERNAL "")
set(_GENEJAX_AUDIT_PACCX_TAG "10.2.6" CACHE STRING "PAccX tag used by the audit PARALLAX configuration")
set(_GENEJAX_AUDIT_GENEX_DIRECT_SOLVER_PATCH "${_GENEJAX_REPO_ROOT}/cmake/genex_parallax_direct_solver.patch" CACHE INTERNAL "")
set(_GENEJAX_AUDIT_GENEX_RUNTIME_PATCH "${_GENEJAX_REPO_ROOT}/cmake/genex_runtime_audit.patch" CACHE INTERNAL "")
set(_GENEJAX_AUDIT_GENEX_STATIC_RHS_GPU_PATCH "${_GENEJAX_REPO_ROOT}/cmake/genex_static_rhs_gpu_consistency.patch" CACHE INTERNAL "")
set(_GENEJAX_GENEX_CMAKELISTS "${_GENEJAX_AUDIT_DIR}/genex-public/CMakeLists.txt" CACHE INTERNAL "")

if(EXISTS "${_GENEJAX_AUDIT_CONFIX_CMAKE_DIR}")
  set(ConfiX_DIR "${_GENEJAX_AUDIT_CONFIX_CMAKE_DIR}" CACHE PATH "ConfiX CMake directory" FORCE)
else()
  message(FATAL_ERROR "Missing sibling ConfiX checkout: ${_GENEJAX_AUDIT_CONFIX_CMAKE_DIR}")
endif()

if(NOT EXISTS "${_GENEJAX_AUDIT_PARALLAX_PROJECT_HOOK}")
  message(FATAL_ERROR "Missing PARALLAX audit project hook: ${_GENEJAX_AUDIT_PARALLAX_PROJECT_HOOK}")
endif()

unset(PARALLAX_SET_FLAGS_FUNCTION CACHE)
unset(PARALLAX_SET_FLAGS_FUNCTION)
unset(REAX_SET_FLAGS_FUNCTION CACHE)
unset(REAX_SET_FLAGS_FUNCTION)

# CMake includes this file immediately after every project(PARALLAX) call.  At
# that point FetchContent has already populated the source directory.
set(CMAKE_PROJECT_PARALLAX_INCLUDE "${_GENEJAX_AUDIT_PARALLAX_PROJECT_HOOK}" CACHE FILEPATH "GeneJAX PARALLAX audit hook" FORCE)

function(_genejax_patch_genex_superbuild_fetches)
  file(READ "${_GENEJAX_GENEX_CMAKELISTS}" _genex_cmake)

  string(REGEX REPLACE
    "FetchContent_Declare\\(PARALLAX[ \t\r\n]+GIT_REPOSITORY[ \t\r\n]+[^ \t\r\n)]+parallax\\.git[ \t\r\n]+GIT_TAG[ \t\r\n]+master[ \t\r\n]+\\)"
    "FetchContent_Declare(PARALLAX\n      GIT_REPOSITORY https://gitlab.mpcdf.mpg.de/phoenix-public/parallax.git\n      GIT_TAG main\n      )"
    _genex_cmake
    "${_genex_cmake}"
  )

  string(REGEX REPLACE
    "FetchContent_Declare\\(REAX[ \t\r\n]+GIT_REPOSITORY[ \t\r\n]+[^ \t\r\n)]+reax\\.git[ \t\r\n]+GIT_TAG[ \t\r\n]+[^ \t\r\n)]+[ \t\r\n]*\\)"
    [=[FetchContent_Declare(REAX
  URL ${GENEX-Superbuild-Project_SOURCE_DIR}/reax
)
set(FETCHCONTENT_SOURCE_DIR_REAX ${GENEX-Superbuild-Project_SOURCE_DIR}/reax)]=]
    _genex_cmake
    "${_genex_cmake}"
  )

  file(WRITE "${_GENEJAX_GENEX_CMAKELISTS}" "${_genex_cmake}")
endfunction()

function(_genejax_patch_genex_direct_solver)
  set(_marker "GENEJAX audit: force the CPU PARALLAX path through the direct solver")
  set(_source_file "${_GENEJAX_AUDIT_DIR}/genex-public/src/mesh/mesh_5d_s.f90")
  file(READ "${_source_file}" _genex_mesh_source)
  string(FIND "${_genex_mesh_source}" "${_marker}" _marker_index)
  if(NOT _marker_index EQUAL -1)
    return()
  endif()

  if(NOT EXISTS "${_GENEJAX_AUDIT_GENEX_DIRECT_SOLVER_PATCH}")
    message(FATAL_ERROR "Missing GENEX direct solver patch: ${_GENEJAX_AUDIT_GENEX_DIRECT_SOLVER_PATCH}")
  endif()

  execute_process(
    COMMAND patch --no-backup-if-mismatch -p1 -i "${_GENEJAX_AUDIT_GENEX_DIRECT_SOLVER_PATCH}"
    WORKING_DIRECTORY "${_GENEJAX_AUDIT_DIR}/genex-public"
    RESULT_VARIABLE _apply_result
    OUTPUT_VARIABLE _apply_output
    ERROR_VARIABLE _apply_error
  )
  if(NOT _apply_result EQUAL 0)
    message(FATAL_ERROR
      "Failed to apply ${_GENEJAX_AUDIT_GENEX_DIRECT_SOLVER_PATCH}\n"
      "${_apply_output}\n${_apply_error}"
    )
endif()
endfunction()

function(_genejax_patch_genex_static_rhs_gpu_consistency)
  if(NOT EXISTS "${_GENEJAX_AUDIT_GENEX_STATIC_RHS_GPU_PATCH}")
    message(FATAL_ERROR "Missing GENEX static RHS GPU consistency patch: ${_GENEJAX_AUDIT_GENEX_STATIC_RHS_GPU_PATCH}")
  endif()

  set(_static_cxx "${_GENEJAX_AUDIT_DIR}/genex-public/src/cxx/operators/op_rhs_vlasov_eq_static.cxx")
  set(_static_ompx "${_GENEJAX_AUDIT_DIR}/genex-public/src/cxx/operators/op_rhs_vlasov_eq_static_ompx.hxx")
  set(_static_acc "${_GENEJAX_AUDIT_DIR}/genex-public/src/cxx/operators/op_rhs_vlasov_eq_static_acc.hxx")

  file(READ "${_static_cxx}" _genex_static_cxx)
  file(READ "${_static_ompx}" _genex_static_ompx)
  file(READ "${_static_acc}" _genex_static_acc)
  string(FIND "${_genex_static_cxx}" "* ((bs_adv + bx_adv + vp_adv) / bps" _mask_marker_index)
  string(FIND "${_genex_static_cxx}" "hyp_y = -this->prefac_hyp_y_mm" _hyp_y_marker_index)
  string(FIND "${_genex_static_ompx}" "this->prefac_H2, \\" _ompx_marker_index)
  string(FIND "${_genex_static_acc}" "this->prefac_H2, \\" _acc_marker_index)
  if(NOT _mask_marker_index EQUAL -1 AND
     NOT _hyp_y_marker_index EQUAL -1 AND
     NOT _ompx_marker_index EQUAL -1 AND
     NOT _acc_marker_index EQUAL -1)
    return()
  endif()
  if(NOT _mask_marker_index EQUAL -1 OR
     NOT _hyp_y_marker_index EQUAL -1 OR
     NOT _ompx_marker_index EQUAL -1 OR
     NOT _acc_marker_index EQUAL -1)
    message(FATAL_ERROR
      "GENEX static RHS GPU consistency patch is only partially applied. "
      "Remove the GENEX source/build tree or restore audit/genex-public before "
      "reconfiguring."
    )
  endif()

  execute_process(
    COMMAND patch --no-backup-if-mismatch -p1 -i "${_GENEJAX_AUDIT_GENEX_STATIC_RHS_GPU_PATCH}"
    WORKING_DIRECTORY "${_GENEJAX_AUDIT_DIR}/genex-public"
    RESULT_VARIABLE _apply_result
    OUTPUT_VARIABLE _apply_output
    ERROR_VARIABLE _apply_error
  )
  if(NOT _apply_result EQUAL 0)
    message(FATAL_ERROR
      "Failed to apply ${_GENEJAX_AUDIT_GENEX_STATIC_RHS_GPU_PATCH}\n"
      "${_apply_output}\n${_apply_error}"
    )
  endif()
endfunction()

function(_genejax_patch_genex_runtime_audit)
  if(NOT EXISTS "${_GENEJAX_AUDIT_GENEX_RUNTIME_PATCH}")
    message(FATAL_ERROR "Missing GENEX runtime audit patch: ${_GENEJAX_AUDIT_GENEX_RUNTIME_PATCH}")
  endif()

  set(_static_source "${_GENEJAX_AUDIT_DIR}/genex-public/src/operators/op_rhs_vlasov_eq_static_cpu_s.f90")
  set(_initial_source "${_GENEJAX_AUDIT_DIR}/genex-public/src/operators/op_set_initial_condition_s.f90")
  set(_params_source "${_GENEJAX_AUDIT_DIR}/genex-public/src/parameters/params_initial_condition_m.f90")
  set(_timestep_source "${_GENEJAX_AUDIT_DIR}/genex-public/src/timestep/timestep_s.f90")

  file(READ "${_static_source}" _genex_static_source)
  file(READ "${_initial_source}" _genex_initial_source)
  file(READ "${_params_source}" _genex_params_source)
  file(READ "${_timestep_source}" _genex_timestep_source)
  string(FIND "${_genex_static_source}" "GENEX_STATIC_AUDIT" _static_marker_index)
  string(FIND "${_genex_initial_source}" "deterministic_noise" _initial_marker_index)
  string(FIND "${_genex_params_source}" "get_noise_level" _params_marker_index)
  string(FIND "${_genex_timestep_source}" "get_use_parallax_gpu_data_explicit" _timestep_marker_index)
  if(NOT _static_marker_index EQUAL -1 AND
     NOT _initial_marker_index EQUAL -1 AND
     NOT _params_marker_index EQUAL -1 AND
     NOT _timestep_marker_index EQUAL -1)
    return()
  endif()
  if(NOT _static_marker_index EQUAL -1 OR
     NOT _initial_marker_index EQUAL -1 OR
     NOT _params_marker_index EQUAL -1 OR
     NOT _timestep_marker_index EQUAL -1)
    message(FATAL_ERROR
      "GENEX runtime audit patch is only partially applied. Remove the GENEX "
      "source/build tree or restore audit/genex-public before reconfiguring."
    )
  endif()

  execute_process(
    COMMAND patch --no-backup-if-mismatch -p1 -i "${_GENEJAX_AUDIT_GENEX_RUNTIME_PATCH}"
    WORKING_DIRECTORY "${_GENEJAX_AUDIT_DIR}/genex-public"
    RESULT_VARIABLE _apply_result
    OUTPUT_VARIABLE _apply_output
    ERROR_VARIABLE _apply_error
  )
  if(NOT _apply_result EQUAL 0)
    message(FATAL_ERROR
      "Failed to apply ${_GENEJAX_AUDIT_GENEX_RUNTIME_PATCH}\n"
      "${_apply_output}\n${_apply_error}"
    )
  endif()
endfunction()

_genejax_patch_genex_superbuild_fetches()
_genejax_patch_genex_direct_solver()
_genejax_patch_genex_static_rhs_gpu_consistency()
_genejax_patch_genex_runtime_audit()
