cmake_minimum_required(VERSION 3.24)

include(FetchContent)

macro(_audit_clear_genex_nested_reax_source_dir var access value current_list_file stack)
  if("${access}" STREQUAL "MODIFIED_ACCESS")
    set(${var} "" CACHE INTERNAL "" FORCE)
    set(${var} "")
  endif()
endmacro()

# Upstream Genex hardcodes FETCHCONTENT_SOURCE_DIR_REAX to a nested source
# directory. Clear that assignment so the provider can supply installed REAX.
variable_watch(FETCHCONTENT_SOURCE_DIR_REAX
  _audit_clear_genex_nested_reax_source_dir)

macro(_audit_make_imported_targets_global)
  foreach(_audit_target ${ARGN})
    if(TARGET "${_audit_target}")
      set_property(TARGET "${_audit_target}" PROPERTY IMPORTED_GLOBAL TRUE)
    endif()
  endforeach()
endmacro()

macro(_audit_find_pim)
  if(NOT TARGET LAPACK::LAPACK)
    find_package(LAPACK REQUIRED QUIET BYPASS_PROVIDER)
  endif()

  if(DEFINED PIM_HOME AND NOT "${PIM_HOME}" STREQUAL "")
    find_package(PIM CONFIG QUIET BYPASS_PROVIDER
      HINTS "${PIM_HOME}" "${PIM_HOME}/share/cmake/pim23")
  elseif(DEFINED ENV{PIM_HOME} AND NOT "$ENV{PIM_HOME}" STREQUAL "")
    find_package(PIM CONFIG QUIET BYPASS_PROVIDER
      HINTS "$ENV{PIM_HOME}" "$ENV{PIM_HOME}/share/cmake/pim23")
  else()
    find_package(PIM CONFIG QUIET BYPASS_PROVIDER)
  endif()

  if(PIM_FOUND)
    _audit_make_imported_targets_global(
      PIM::PIM-Library
      PIM::PIM-LibraryCommon)
  endif()
endmacro()

macro(_audit_find_paccx)
  if(DEFINED PACCX_HOME AND NOT "${PACCX_HOME}" STREQUAL "")
    find_package(PAccX CONFIG QUIET BYPASS_PROVIDER
      HINTS "${PACCX_HOME}" "${PACCX_HOME}/share/cmake/PAccX")
  elseif(DEFINED ENV{PACCX_HOME} AND NOT "$ENV{PACCX_HOME}" STREQUAL "")
    find_package(PAccX CONFIG QUIET BYPASS_PROVIDER
      HINTS "$ENV{PACCX_HOME}" "$ENV{PACCX_HOME}/share/cmake/PAccX")
  else()
    find_package(PAccX CONFIG QUIET BYPASS_PROVIDER)
  endif()

  if(PAccX_FOUND)
    _audit_make_imported_targets_global(
      PAccX::C_API
      PAccX::PAccX-library
      PAccX::PAccX-data_structures-library
      PAccX::PAccX-csr_solver-library
      PAccX::PAccX-infrastructure-library
      PAccX::PAccX-gmres_minimizer-library)
  endif()
endmacro()

macro(_audit_find_reax)
  set(_audit_reax_dir "")
  if(DEFINED REAX_HOME AND NOT "${REAX_HOME}" STREQUAL "")
    set(_audit_reax_dir "${REAX_HOME}/share/cmake/REAX")
  elseif(DEFINED ENV{REAX_HOME} AND NOT "$ENV{REAX_HOME}" STREQUAL "")
    set(_audit_reax_dir "$ENV{REAX_HOME}/share/cmake/REAX")
  endif()

  if(_audit_reax_dir AND EXISTS "${_audit_reax_dir}/REAXTargets.cmake")
    include("${_audit_reax_dir}/REAXTargets.cmake")
    _audit_make_imported_targets_global(REAX::REAX-Library)
    set(REAX_FOUND TRUE)
  endif()
endmacro()

macro(_audit_find_parallax)
  _audit_find_pim()
  _audit_find_paccx()

  if(DEFINED PARALLAX_HOME AND NOT "${PARALLAX_HOME}" STREQUAL "")
    find_package(PARALLAX CONFIG QUIET BYPASS_PROVIDER
      HINTS "${PARALLAX_HOME}/share/cmake/PARALLAX")
  elseif(DEFINED ENV{PARALLAX_HOME} AND NOT "$ENV{PARALLAX_HOME}" STREQUAL "")
    find_package(PARALLAX CONFIG QUIET BYPASS_PROVIDER
      HINTS "$ENV{PARALLAX_HOME}/share/cmake/PARALLAX")
  else()
    find_package(PARALLAX CONFIG QUIET BYPASS_PROVIDER)
  endif()

  if(PARALLAX_FOUND)
    _audit_make_imported_targets_global(PARALLAX::PARALLAX-Library)
  endif()
endmacro()

macro(_audit_find_openmp)
  set(_audit_openmp_wants_cxx FALSE)
  foreach(_audit_arg ${ARGN})
    if("${_audit_arg}" STREQUAL "CXX")
      set(_audit_openmp_wants_cxx TRUE)
    endif()
  endforeach()

  if(_audit_openmp_wants_cxx)
    if(NOT TARGET OpenMP::OpenMP_CXX)
      add_library(OpenMP::OpenMP_CXX INTERFACE IMPORTED GLOBAL)
      set_target_properties(OpenMP::OpenMP_CXX PROPERTIES
        INTERFACE_COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CXX>:-mp>"
        INTERFACE_LINK_OPTIONS "-mp")
    endif()
    set(OpenMP_CXX_FLAGS "-mp")
    set(OpenMP_CXX_INCLUDE_DIRS "")
    set(OpenMP_CXX_LIB_NAMES "")
    set(OpenMP_CXX_LIBRARIES "")
    set(OpenMP_CXX_FOUND TRUE)
    set(OpenMP_FOUND TRUE)
  endif()
endmacro()

macro(_audit_find_mpi)
  set(_audit_mpi_wants_cxx FALSE)
  foreach(_audit_arg ${ARGN})
    if("${_audit_arg}" STREQUAL "CXX")
      set(_audit_mpi_wants_cxx TRUE)
    endif()
  endforeach()

  if(_audit_mpi_wants_cxx)
    if(NOT MPI_CXX_COMPILER AND DEFINED ENV{MPI_CXX_COMPILER})
      set(MPI_CXX_COMPILER "$ENV{MPI_CXX_COMPILER}")
    endif()
    if(NOT MPI_CXX_COMPILER)
      set(MPI_CXX_COMPILER "/usr/bin/mpicxx")
    endif()

    if(NOT MPI_CXX_INCLUDE_DIRS)
      set(MPI_CXX_INCLUDE_DIRS "${MPI_CXX_ADDITIONAL_INCLUDE_DIRS}")
    endif()
    if(NOT MPI_CXX_INCLUDE_DIRS AND MPI_CXX_HEADER_DIR)
      set(MPI_CXX_INCLUDE_DIRS "${MPI_CXX_HEADER_DIR}")
    endif()

    find_library(_audit_mpi_cxx_library mpi_cxx)
    find_library(_audit_mpi_library mpi)
    set(MPI_CXX_LIBRARIES "")
    if(_audit_mpi_cxx_library)
      list(APPEND MPI_CXX_LIBRARIES "${_audit_mpi_cxx_library}")
    endif()
    if(_audit_mpi_library)
      list(APPEND MPI_CXX_LIBRARIES "${_audit_mpi_library}")
    endif()

    if(NOT TARGET MPI::MPI_CXX)
      add_library(MPI::MPI_CXX INTERFACE IMPORTED GLOBAL)
      set_target_properties(MPI::MPI_CXX PROPERTIES
        INTERFACE_INCLUDE_DIRECTORIES "${MPI_CXX_INCLUDE_DIRS}"
        INTERFACE_LINK_LIBRARIES "${MPI_CXX_LIBRARIES}")
    endif()

    set(MPI_CXX_COMPILE_OPTIONS "")
    set(MPI_CXX_COMPILE_DEFINITIONS "")
    set(MPI_CXX_LINK_FLAGS "")
    set(MPI_CXX_FOUND TRUE)
    set(MPI_FOUND TRUE)
  endif()
endmacro()

macro(audit_provide_dependency method dep_name)
  string(TOLOWER "${dep_name}" _audit_dep_name_lower)

  if("${method}" STREQUAL "FIND_PACKAGE")
    if("${dep_name}" STREQUAL "PIM")
      _audit_find_pim()
    elseif("${dep_name}" STREQUAL "PAccX")
      _audit_find_paccx()
    elseif("${dep_name}" STREQUAL "REAX")
      _audit_find_reax()
    elseif("${dep_name}" STREQUAL "PARALLAX")
      _audit_find_parallax()
    elseif("${dep_name}" STREQUAL "OpenMP")
      _audit_find_openmp(${ARGN})
    elseif("${dep_name}" STREQUAL "MPI")
      _audit_find_mpi(${ARGN})
    endif()
  elseif("${method}" STREQUAL "FETCHCONTENT_MAKEAVAILABLE_SERIAL")
    if("${_audit_dep_name_lower}" STREQUAL "pim-project")
      _audit_find_pim()
      if(PIM_FOUND)
        FetchContent_SetPopulated("${dep_name}")
      endif()
    elseif("${_audit_dep_name_lower}" STREQUAL "paccx")
      _audit_find_paccx()
      if(PAccX_FOUND)
        FetchContent_SetPopulated("${dep_name}")
      endif()
    elseif("${_audit_dep_name_lower}" STREQUAL "reax")
      _audit_find_reax()
      if(REAX_FOUND)
        set(reax_BINARY_DIR "${_audit_reax_dir}")
        FetchContent_SetPopulated("${dep_name}" BINARY_DIR "${_audit_reax_dir}")
      endif()
    elseif("${_audit_dep_name_lower}" STREQUAL "parallax")
      _audit_find_parallax()
      if(PARALLAX_FOUND)
        set(parallax_BINARY_DIR "${PARALLAX_DIR}")
        FetchContent_SetPopulated("${dep_name}" BINARY_DIR "${PARALLAX_DIR}")
      endif()
    endif()
  endif()
endmacro()

cmake_language(
  SET_DEPENDENCY_PROVIDER audit_provide_dependency
  SUPPORTED_METHODS
    FIND_PACKAGE
    FETCHCONTENT_MAKEAVAILABLE_SERIAL)
