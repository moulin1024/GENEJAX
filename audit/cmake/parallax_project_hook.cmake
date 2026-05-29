# Patch the PARALLAX source tree after GENEX FetchContent has populated it.

if(NOT PROJECT_NAME STREQUAL "PARALLAX")
  return()
endif()

set(_genejax_parallax_stamp "${PROJECT_SOURCE_DIR}/.genejax_rk4_trace_patch_applied")
set(_genejax_parallax_marker "logical function use_rk4_trace")

if(NOT EXISTS "${_GENEJAX_AUDIT_PARALLAX_PATCH}")
  message(FATAL_ERROR "Missing PARALLAX RK4 trace patch: ${_GENEJAX_AUDIT_PARALLAX_PATCH}")
endif()

set(_genejax_fieldline_tracer "${PROJECT_SOURCE_DIR}/src/mappings/fieldline_tracer_m.f90")
if(NOT EXISTS "${_genejax_fieldline_tracer}")
  message(FATAL_ERROR "Missing PARALLAX fieldline tracer source: ${_genejax_fieldline_tracer}")
endif()

file(READ "${_genejax_fieldline_tracer}" _genejax_fieldline_source)
string(FIND "${_genejax_fieldline_source}" "${_genejax_parallax_marker}" _genejax_marker_index)

if(_genejax_marker_index EQUAL -1)
  execute_process(
    COMMAND patch --no-backup-if-mismatch -p1 -i "${_GENEJAX_AUDIT_PARALLAX_PATCH}"
    WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}"
    RESULT_VARIABLE _genejax_apply_result
    OUTPUT_VARIABLE _genejax_apply_output
    ERROR_VARIABLE _genejax_apply_error
  )
  if(NOT _genejax_apply_result EQUAL 0)
    message(FATAL_ERROR
      "Failed to apply ${_GENEJAX_AUDIT_PARALLAX_PATCH}\n"
      "${_genejax_apply_output}\n${_genejax_apply_error}"
    )
  endif()
endif()

foreach(_genejax_submodule_needing_error_info IN ITEMS
  "src/equilibria/dommaschk_equilibria/dommaschk_equilibrium_netcdf_s.f90"
  "src/helmholtz/helmholtz_solver_mgmres_cxx_s.f90"
  "src/mesh/mesh_cart_build_s.f90"
  "src/mesh/mesh_cart_s.f90"
  "src/solver3d/solver3d_CERFACS_s.f90"
  "src/solver3d/solver3d_PIM_s.f90"
)
  set(_genejax_submodule_path "${PROJECT_SOURCE_DIR}/${_genejax_submodule_needing_error_info}")
  if(NOT EXISTS "${_genejax_submodule_path}")
    message(FATAL_ERROR "Missing PARALLAX source: ${_genejax_submodule_path}")
  endif()

  file(READ "${_genejax_submodule_path}" _genejax_submodule_source)
  string(FIND "${_genejax_submodule_source}" "use error_handling_m, only : error_info_t" _genejax_error_info_index)
  if(_genejax_error_info_index EQUAL -1)
    string(FIND "${_genejax_submodule_source}" "\n" _genejax_first_newline)
    if(_genejax_first_newline EQUAL -1)
      message(FATAL_ERROR "Cannot patch malformed PARALLAX source: ${_genejax_submodule_path}")
    endif()
    math(EXPR _genejax_after_first_line "${_genejax_first_newline} + 1")
    string(SUBSTRING "${_genejax_submodule_source}" 0 "${_genejax_after_first_line}" _genejax_first_line)
    string(SUBSTRING "${_genejax_submodule_source}" "${_genejax_after_first_line}" -1 _genejax_rest)
    set(_genejax_submodule_source
        "${_genejax_first_line}    use error_handling_m, only : error_info_t\n${_genejax_rest}")
    file(WRITE "${_genejax_submodule_path}" "${_genejax_submodule_source}")
  endif()
endforeach()

set(_genejax_paccx_cmake "${PROJECT_SOURCE_DIR}/external/upstream/PAccX/CMakeLists.txt")
if(NOT EXISTS "${_genejax_paccx_cmake}")
  message(FATAL_ERROR "Missing PARALLAX PAccX FetchContent file: ${_genejax_paccx_cmake}")
endif()

file(READ "${_genejax_paccx_cmake}" _genejax_paccx_fetchcontent)
string(REGEX REPLACE
  "GIT_TAG[ \t\r\n]+[^ \t\r\n)]+"
  "GIT_TAG ${_GENEJAX_AUDIT_PACCX_TAG}"
  _genejax_paccx_fetchcontent
  "${_genejax_paccx_fetchcontent}"
)
file(WRITE "${_genejax_paccx_cmake}" "${_genejax_paccx_fetchcontent}")

file(WRITE "${_genejax_parallax_stamp}" "${_GENEJAX_AUDIT_PARALLAX_PATCH}\nPAccX ${_GENEJAX_AUDIT_PACCX_TAG}\n")
message(STATUS "GeneJAX PARALLAX audit patch is applied in ${PROJECT_SOURCE_DIR}")
