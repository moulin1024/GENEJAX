# Route GENEX FetchContent dependencies to the audited nested checkouts.
#
# Some audited projects still set FetchContent source directories to their
# historical in-tree submodule paths. This file is included at configure time
# with CMAKE_PROJECT_TOP_LEVEL_INCLUDES and uses variable watches to keep those
# paths pinned to the audit repositories without editing upstream sources.

get_filename_component(_GENEJAX_AUDIT_DIR "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
get_filename_component(_GENEJAX_REPO_ROOT "${_GENEJAX_AUDIT_DIR}/.." ABSOLUTE)
set(_GENEJAX_AUDIT_DIR "${_GENEJAX_AUDIT_DIR}" CACHE INTERNAL "genejax audit checkout root")

set(_GENEJAX_AUDIT_CONFIX_CMAKE_DIR "${_GENEJAX_AUDIT_DIR}/confix/cmake" CACHE INTERNAL "")
set(_GENEJAX_AUDIT_PARALLAX_SOURCE_DIR "${_GENEJAX_AUDIT_DIR}/genex-public/parallax" CACHE INTERNAL "")
set(_GENEJAX_AUDIT_PARALLAX_PATCH "${_GENEJAX_REPO_ROOT}/cmake/parallax_rk4_trace.patch" CACHE INTERNAL "")
set(_GENEJAX_AUDIT_PARALLAX_OVERLAY_DIR "${CMAKE_BINARY_DIR}/_genejax_audit_overlays/parallax-rk4" CACHE INTERNAL "")
set(_GENEJAX_AUDIT_PACCX_TAG "10.2.6" CACHE STRING "PAccX tag used by the audit PARALLAX overlay")
set(_GENEJAX_AUDIT_GENEX_DIRECT_SOLVER_PATCH "${_GENEJAX_REPO_ROOT}/cmake/genex_parallax_direct_solver.patch" CACHE INTERNAL "")
set(_GENEJAX_AUDIT_GENEX_MMS_RK4_TRACE_PATCH "${_GENEJAX_REPO_ROOT}/cmake/genex_mms_rk4_trace_env.patch" CACHE INTERNAL "")
set(_GENEJAX_AUDIT_REAX_FLAGS_INCLUDE_PATCH "${_GENEJAX_REPO_ROOT}/cmake/genex_reax_flags_include.patch" CACHE INTERNAL "")
set(_GENEJAX_AUDIT_FETCHCONTENT_SOURCE_DIR_REAX "${_GENEJAX_AUDIT_DIR}/genex-public/reax" CACHE INTERNAL "")

if(EXISTS "${_GENEJAX_AUDIT_CONFIX_CMAKE_DIR}")
  set(ConfiX_DIR "${_GENEJAX_AUDIT_CONFIX_CMAKE_DIR}" CACHE PATH "ConfiX CMake directory" FORCE)
else()
  message(FATAL_ERROR "Missing sibling ConfiX checkout: ${_GENEJAX_AUDIT_CONFIX_CMAKE_DIR}")
endif()

function(_genejax_prepare_parallax_rk4_overlay)
  set(_stamp "${_GENEJAX_AUDIT_PARALLAX_OVERLAY_DIR}/.genejax_rk4_overlay_applied")
  if(EXISTS "${_stamp}")
    return()
  endif()

  if(NOT EXISTS "${_GENEJAX_AUDIT_PARALLAX_PATCH}")
    message(FATAL_ERROR "Missing PARALLAX RK4 trace patch: ${_GENEJAX_AUDIT_PARALLAX_PATCH}")
  endif()

  file(REMOVE_RECURSE "${_GENEJAX_AUDIT_PARALLAX_OVERLAY_DIR}")
  file(MAKE_DIRECTORY "${_GENEJAX_AUDIT_PARALLAX_OVERLAY_DIR}")
  file(COPY "${_GENEJAX_AUDIT_PARALLAX_SOURCE_DIR}/" DESTINATION "${_GENEJAX_AUDIT_PARALLAX_OVERLAY_DIR}")
  file(REMOVE "${_GENEJAX_AUDIT_PARALLAX_OVERLAY_DIR}/.git")

  execute_process(
    COMMAND patch -p1 -i "${_GENEJAX_AUDIT_PARALLAX_PATCH}"
    WORKING_DIRECTORY "${_GENEJAX_AUDIT_PARALLAX_OVERLAY_DIR}"
    RESULT_VARIABLE _apply_result
    OUTPUT_VARIABLE _apply_output
    ERROR_VARIABLE _apply_error
  )
  if(NOT _apply_result EQUAL 0)
    message(FATAL_ERROR
      "Failed to apply ${_GENEJAX_AUDIT_PARALLAX_PATCH}\n"
      "${_apply_output}\n${_apply_error}"
    )
  endif()

  set(_paccx_cmake "${_GENEJAX_AUDIT_PARALLAX_OVERLAY_DIR}/external/upstream/PAccX/CMakeLists.txt")
  if(NOT EXISTS "${_paccx_cmake}")
    message(FATAL_ERROR "Missing PARALLAX PAccX FetchContent file: ${_paccx_cmake}")
  endif()
  file(READ "${_paccx_cmake}" _paccx_fetchcontent)
  string(REGEX REPLACE
    "GIT_TAG[ \t\r\n]+[^ \t\r\n)]+"
    "GIT_TAG ${_GENEJAX_AUDIT_PACCX_TAG}"
    _paccx_fetchcontent
    "${_paccx_fetchcontent}"
  )
  file(WRITE "${_paccx_cmake}" "${_paccx_fetchcontent}")

  file(WRITE "${_stamp}" "${_GENEJAX_AUDIT_PARALLAX_PATCH}\nPAccX ${_GENEJAX_AUDIT_PACCX_TAG}\n")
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

function(_genejax_patch_genex_mms_rk4_trace_env)
  set(_marker "PARALLAX_TRACE_INTEGRATOR")
  set(_source_file "${_GENEJAX_AUDIT_DIR}/genex-public/cmake/python/genex_prebuilder/create_slurm_script.py")
  file(READ "${_source_file}" _genex_slurm_source)
  string(FIND "${_genex_slurm_source}" "${_marker}" _marker_index)
  if(NOT _marker_index EQUAL -1)
    return()
  endif()

  if(NOT EXISTS "${_GENEJAX_AUDIT_GENEX_MMS_RK4_TRACE_PATCH}")
    message(FATAL_ERROR "Missing GENEX MMS RK4 trace env patch: ${_GENEJAX_AUDIT_GENEX_MMS_RK4_TRACE_PATCH}")
  endif()

  execute_process(
    COMMAND patch --no-backup-if-mismatch -p1 -i "${_GENEJAX_AUDIT_GENEX_MMS_RK4_TRACE_PATCH}"
    WORKING_DIRECTORY "${_GENEJAX_AUDIT_DIR}/genex-public"
    RESULT_VARIABLE _apply_result
    OUTPUT_VARIABLE _apply_output
    ERROR_VARIABLE _apply_error
  )
  if(NOT _apply_result EQUAL 0)
    message(FATAL_ERROR
      "Failed to apply ${_GENEJAX_AUDIT_GENEX_MMS_RK4_TRACE_PATCH}\n"
      "${_apply_output}\n${_apply_error}"
    )
  endif()
endfunction()

function(_genejax_patch_reax_flags_include)
  set(_source_file "${_GENEJAX_AUDIT_DIR}/genex-public/reax/CMakeLists.txt")
  file(READ "${_source_file}" _reax_source)
  string(FIND "${_reax_source}" [=[if(NOT COMMAND ${REAX_SET_FLAGS_FUNCTION})]=] _marker_index)
  if(NOT _marker_index EQUAL -1)
    return()
  endif()

  if(NOT EXISTS "${_GENEJAX_AUDIT_REAX_FLAGS_INCLUDE_PATCH}")
    message(FATAL_ERROR "Missing REAX flags include patch: ${_GENEJAX_AUDIT_REAX_FLAGS_INCLUDE_PATCH}")
  endif()

  execute_process(
    COMMAND patch --no-backup-if-mismatch -p1 -i "${_GENEJAX_AUDIT_REAX_FLAGS_INCLUDE_PATCH}"
    WORKING_DIRECTORY "${_GENEJAX_AUDIT_DIR}/genex-public"
    RESULT_VARIABLE _apply_result
    OUTPUT_VARIABLE _apply_output
    ERROR_VARIABLE _apply_error
  )
  if(NOT _apply_result EQUAL 0)
    message(FATAL_ERROR
      "Failed to apply ${_GENEJAX_AUDIT_REAX_FLAGS_INCLUDE_PATCH}\n"
      "${_apply_output}\n${_apply_error}"
    )
  endif()
endfunction()

_genejax_patch_genex_direct_solver()
_genejax_patch_reax_flags_include()
_genejax_patch_genex_mms_rk4_trace_env()
_genejax_prepare_parallax_rk4_overlay()

set(_GENEJAX_AUDIT_FETCHCONTENT_SOURCE_DIR_PARALLAX "${_GENEJAX_AUDIT_PARALLAX_OVERLAY_DIR}" CACHE INTERNAL "")

function(_genejax_force_audit_fetchcontent_path variable access value current_list_file stack)
  if(NOT access STREQUAL "MODIFIED_ACCESS")
    return()
  endif()

  if(variable STREQUAL "FETCHCONTENT_SOURCE_DIR_PARALLAX")
    set(${variable} "${_GENEJAX_AUDIT_FETCHCONTENT_SOURCE_DIR_PARALLAX}" PARENT_SCOPE)
  elseif(variable STREQUAL "FETCHCONTENT_SOURCE_DIR_REAX")
    set(${variable} "${_GENEJAX_AUDIT_FETCHCONTENT_SOURCE_DIR_REAX}" PARENT_SCOPE)
  endif()
endfunction()

set(FETCHCONTENT_SOURCE_DIR_PARALLAX "${_GENEJAX_AUDIT_FETCHCONTENT_SOURCE_DIR_PARALLAX}")
set(FETCHCONTENT_SOURCE_DIR_REAX "${_GENEJAX_AUDIT_FETCHCONTENT_SOURCE_DIR_REAX}")

variable_watch(FETCHCONTENT_SOURCE_DIR_PARALLAX _genejax_force_audit_fetchcontent_path)
variable_watch(FETCHCONTENT_SOURCE_DIR_REAX _genejax_force_audit_fetchcontent_path)
