# Route GENEX FetchContent dependencies to the sibling audit checkouts.
#
# Some audited projects still set FetchContent source directories to their
# historical in-tree submodule paths. This file is included at configure time
# with CMAKE_PROJECT_TOP_LEVEL_INCLUDES and uses variable watches to keep those
# paths pinned to the audit repositories without editing upstream sources.

get_filename_component(_GENEJAX_AUDIT_DIR "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
get_filename_component(_GENEJAX_REPO_ROOT "${_GENEJAX_AUDIT_DIR}/.." ABSOLUTE)
set(_GENEJAX_AUDIT_DIR "${_GENEJAX_AUDIT_DIR}" CACHE INTERNAL "genejax audit checkout root")

set(_GENEJAX_AUDIT_PARALLAX_SOURCE_DIR "${_GENEJAX_AUDIT_DIR}/genex-public/parallax" CACHE INTERNAL "")
set(_GENEJAX_AUDIT_PARALLAX_PATCH "${_GENEJAX_REPO_ROOT}/cmake/parallax_rk4_trace.patch" CACHE INTERNAL "")
set(_GENEJAX_AUDIT_PARALLAX_OVERLAY_DIR "${CMAKE_BINARY_DIR}/_genejax_audit_overlays/parallax-rk4" CACHE INTERNAL "")
set(_GENEJAX_AUDIT_FETCHCONTENT_SOURCE_DIR_REAX "${_GENEJAX_AUDIT_DIR}/genex-public/reax" CACHE INTERNAL "")
set(_GENEJAX_AUDIT_FETCHCONTENT_SOURCE_DIR_PACCX "${_GENEJAX_AUDIT_DIR}/paccx" CACHE INTERNAL "")
set(_GENEJAX_AUDIT_FETCHCONTENT_SOURCE_DIR_PIM_PROJECT "${_GENEJAX_AUDIT_DIR}/pim" CACHE INTERNAL "")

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

  file(WRITE "${_stamp}" "${_GENEJAX_AUDIT_PARALLAX_PATCH}\n")
endfunction()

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
  elseif(variable STREQUAL "FETCHCONTENT_SOURCE_DIR_PACCX")
    set(${variable} "${_GENEJAX_AUDIT_FETCHCONTENT_SOURCE_DIR_PACCX}" PARENT_SCOPE)
  elseif(variable STREQUAL "FETCHCONTENT_SOURCE_DIR_PIM-PROJECT")
    set(${variable} "${_GENEJAX_AUDIT_FETCHCONTENT_SOURCE_DIR_PIM_PROJECT}" PARENT_SCOPE)
  elseif(variable STREQUAL "FETCHCONTENT_SOURCE_DIR_PIM_PROJECT")
    set(${variable} "${_GENEJAX_AUDIT_FETCHCONTENT_SOURCE_DIR_PIM_PROJECT}" PARENT_SCOPE)
  endif()
endfunction()

set(FETCHCONTENT_SOURCE_DIR_PARALLAX "${_GENEJAX_AUDIT_FETCHCONTENT_SOURCE_DIR_PARALLAX}")
set(FETCHCONTENT_SOURCE_DIR_REAX "${_GENEJAX_AUDIT_FETCHCONTENT_SOURCE_DIR_REAX}")
set(FETCHCONTENT_SOURCE_DIR_PACCX "${_GENEJAX_AUDIT_FETCHCONTENT_SOURCE_DIR_PACCX}")
set(FETCHCONTENT_SOURCE_DIR_PIM-PROJECT "${_GENEJAX_AUDIT_FETCHCONTENT_SOURCE_DIR_PIM_PROJECT}")
set(FETCHCONTENT_SOURCE_DIR_PIM_PROJECT "${_GENEJAX_AUDIT_FETCHCONTENT_SOURCE_DIR_PIM_PROJECT}")

variable_watch(FETCHCONTENT_SOURCE_DIR_PARALLAX _genejax_force_audit_fetchcontent_path)
variable_watch(FETCHCONTENT_SOURCE_DIR_REAX _genejax_force_audit_fetchcontent_path)
variable_watch(FETCHCONTENT_SOURCE_DIR_PACCX _genejax_force_audit_fetchcontent_path)
variable_watch(FETCHCONTENT_SOURCE_DIR_PIM-PROJECT _genejax_force_audit_fetchcontent_path)
variable_watch(FETCHCONTENT_SOURCE_DIR_PIM_PROJECT _genejax_force_audit_fetchcontent_path)
