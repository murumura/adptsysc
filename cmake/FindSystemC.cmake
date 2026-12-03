# Locate a SystemC SDK while preserving the project's legacy result variables.
set(SystemC_ROOT "" CACHE PATH "SystemC installation prefix")

find_path(SYSTEMC_INCLUDE_DIR
  NAMES systemc.h
  HINTS "${SystemC_ROOT}" ENV SYSTEMC_ROOT ENV SYSTEMC_HOME
  PATH_SUFFIXES include
  DOC "SystemC header directory"
)

find_library(SYSTEMC_LIBRARY
  NAMES systemc
  HINTS "${SystemC_ROOT}" ENV SYSTEMC_ROOT ENV SYSTEMC_HOME
  PATH_SUFFIXES lib lib64 lib-linux lib-linux64 "lib/${CMAKE_LIBRARY_ARCHITECTURE}"
  DOC "SystemC library"
)

set(SystemC_VERSION "")
set(_SystemC_VERSION_HEADER "${SYSTEMC_INCLUDE_DIR}/sysc/kernel/sc_ver.h")
if(EXISTS "${_SystemC_VERSION_HEADER}")
  foreach(_SystemC_PART MAJOR MINOR PATCH)
    file(STRINGS "${_SystemC_VERSION_HEADER}" _SystemC_LINE
      REGEX "^#define[ \t]+SC_VERSION_${_SystemC_PART}[ \t]+[0-9]+")
    string(REGEX MATCH "SC_VERSION_${_SystemC_PART}[ \t]+([0-9]+)" _SystemC_MATCH "${_SystemC_LINE}")
    set(_SystemC_${_SystemC_PART} "${CMAKE_MATCH_1}")
  endforeach()
  if(NOT "${_SystemC_MAJOR}" STREQUAL "" AND
     NOT "${_SystemC_MINOR}" STREQUAL "" AND
     NOT "${_SystemC_PATCH}" STREQUAL "")
    set(SystemC_VERSION "${_SystemC_MAJOR}.${_SystemC_MINOR}.${_SystemC_PATCH}")
  endif()
endif()

include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(SystemC
  REQUIRED_VARS SYSTEMC_INCLUDE_DIR SYSTEMC_LIBRARY
  VERSION_VAR SystemC_VERSION
)

if(SystemC_FOUND)
  find_package(Threads REQUIRED)
  if(NOT TARGET SystemC::systemc)
    add_library(SystemC::systemc UNKNOWN IMPORTED)
    set_target_properties(SystemC::systemc PROPERTIES
      IMPORTED_LOCATION "${SYSTEMC_LIBRARY}"
      INTERFACE_INCLUDE_DIRECTORIES "${SYSTEMC_INCLUDE_DIR}"
      INTERFACE_LINK_LIBRARIES Threads::Threads
    )
  endif()
  set(SystemC_INCLUDE_DIRS "${SYSTEMC_INCLUDE_DIR}")
  set(SystemC_LIBRARIES SystemC::systemc)
endif()

mark_as_advanced(SYSTEMC_INCLUDE_DIR SYSTEMC_LIBRARY)
