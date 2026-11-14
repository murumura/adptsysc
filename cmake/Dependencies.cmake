include_guard()
include(FetchContent)

set(ADPT_DEPENDENCY_DIRS
  "${FETCHCONTENT_BASE_DIR}"
  "${CMAKE_CURRENT_BINARY_DIR}/_deps"
  "${CMAKE_CURRENT_BINARY_DIR}/../_deps"
  "${CMAKE_CURRENT_SOURCE_DIR}/build/_deps"
)
list(REMOVE_DUPLICATES ADPT_DEPENDENCY_DIRS)

set(ADPT_EIGEN_HINTS "")
set(ADPT_JSON_HINTS "")
set(ADPT_GTEST_HINTS "")
foreach(DEPENDENCY_DIR IN LISTS ADPT_DEPENDENCY_DIRS)
  list(APPEND ADPT_EIGEN_HINTS "${DEPENDENCY_DIR}/eigen-src")
  list(APPEND ADPT_JSON_HINTS "${DEPENDENCY_DIR}/json-src/include")
  list(APPEND ADPT_GTEST_HINTS "${DEPENDENCY_DIR}/googletest-src")
endforeach()

# Eigen and JSON are header-only. Use their package targets when installed,
# otherwise reuse headers from the existing build or populate their sources.
if(NOT TARGET Eigen3::Eigen)
  if(NOT DOWNLOAD_EIGEN AND NOT EIGEN3_INCLUDE_DIR)
    find_package(Eigen3 CONFIG QUIET)
  endif()

  if(NOT TARGET Eigen3::Eigen)
    if(NOT DOWNLOAD_EIGEN)
      find_path(EIGEN3_INCLUDE_DIR Eigen/Dense
        HINTS ${ADPT_EIGEN_HINTS}
        PATH_SUFFIXES eigen3
      )
    endif()

    if(DOWNLOAD_EIGEN OR NOT EIGEN3_INCLUDE_DIR)
      if(NOT FETCHCONTENT_SOURCE_DIR_EIGEN)
        foreach(SOURCE_DIR IN LISTS ADPT_EIGEN_HINTS)
          if(EXISTS "${SOURCE_DIR}/Eigen/Dense")
            set(FETCHCONTENT_SOURCE_DIR_EIGEN "${SOURCE_DIR}")
            break()
          endif()
        endforeach()
      endif()

      FetchContent_Declare(
        eigen
        GIT_REPOSITORY https://gitlab.com/libeigen/eigen.git
        GIT_TAG 3.4.0
        GIT_SHALLOW TRUE
        GIT_PROGRESS TRUE
        SOURCE_SUBDIR adpt-header-only
      )
      FetchContent_MakeAvailable(eigen)
      set(EIGEN3_INCLUDE_DIR "${eigen_SOURCE_DIR}" CACHE PATH "Eigen header directory" FORCE)
    endif()

    if(NOT EXISTS "${EIGEN3_INCLUDE_DIR}/Eigen/Dense")
      message(FATAL_ERROR "Invalid EIGEN3_INCLUDE_DIR: ${EIGEN3_INCLUDE_DIR}")
    endif()

    add_library(adpt_eigen_headers INTERFACE)
    target_include_directories(adpt_eigen_headers SYSTEM INTERFACE "${EIGEN3_INCLUDE_DIR}")
    add_library(Eigen3::Eigen ALIAS adpt_eigen_headers)
  endif()
endif()

if(NOT TARGET nlohmann_json::nlohmann_json)
  if(NOT NLOHMANN_JSON_INCLUDE_DIR)
    find_package(nlohmann_json CONFIG QUIET)
  endif()

  if(NOT TARGET nlohmann_json::nlohmann_json)
    find_path(NLOHMANN_JSON_INCLUDE_DIR nlohmann/json.hpp
      HINTS ${ADPT_JSON_HINTS}
    )

    if(NOT NLOHMANN_JSON_INCLUDE_DIR)
      FetchContent_Declare(
        json
        GIT_REPOSITORY https://github.com/nlohmann/json
        GIT_TAG v3.12.0
        GIT_SHALLOW TRUE
        SOURCE_SUBDIR adpt-header-only
      )
      FetchContent_MakeAvailable(json)
      set(NLOHMANN_JSON_INCLUDE_DIR "${json_SOURCE_DIR}/include" CACHE PATH "JSON header directory" FORCE)
    endif()

    if(NOT EXISTS "${NLOHMANN_JSON_INCLUDE_DIR}/nlohmann/json.hpp")
      message(FATAL_ERROR "Invalid NLOHMANN_JSON_INCLUDE_DIR: ${NLOHMANN_JSON_INCLUDE_DIR}")
    endif()

    add_library(adpt_json_headers INTERFACE)
    target_include_directories(adpt_json_headers SYSTEM INTERFACE "${NLOHMANN_JSON_INCLUDE_DIR}")
    add_library(nlohmann_json::nlohmann_json ALIAS adpt_json_headers)
  endif()
endif()

if((ADPT_TEST OR ADPT_ADAPTIVE_ONLY) AND NOT TARGET GTest::gtest_main)
  if(GOOGLETEST_SOURCE_DIR)
    add_subdirectory(
      "${GOOGLETEST_SOURCE_DIR}"
      "${CMAKE_CURRENT_BINARY_DIR}/googletest"
      EXCLUDE_FROM_ALL
    )
  else()
    find_package(GTest CONFIG QUIET)
    if(NOT TARGET GTest::gtest_main)
      if(NOT FETCHCONTENT_SOURCE_DIR_GOOGLETEST)
        foreach(SOURCE_DIR IN LISTS ADPT_GTEST_HINTS)
          if(EXISTS "${SOURCE_DIR}/googletest/include/gtest/gtest.h")
            set(FETCHCONTENT_SOURCE_DIR_GOOGLETEST "${SOURCE_DIR}")
            break()
          endif()
        endforeach()
      endif()

      FetchContent_Declare(
        googletest
        GIT_REPOSITORY https://github.com/google/googletest.git
        GIT_TAG v1.14.0
        GIT_SHALLOW TRUE
      )
      FetchContent_MakeAvailable(googletest)
    endif()
  endif()
endif()

get_target_property(ADPT_EIGEN_INCLUDE_DIRS Eigen3::Eigen INTERFACE_INCLUDE_DIRECTORIES)
get_target_property(ADPT_JSON_INCLUDE_DIRS nlohmann_json::nlohmann_json INTERFACE_INCLUDE_DIRECTORIES)
message(STATUS "--[ADPT-INFO] Eigen includes: ${ADPT_EIGEN_INCLUDE_DIRS}")
message(STATUS "--[ADPT-INFO] JSON includes : ${ADPT_JSON_INCLUDE_DIRS}")
