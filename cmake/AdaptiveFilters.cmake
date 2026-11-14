set(ADPT_ADAPTIVE_HEADERS
  src/adptsysc/object.hh
  src/adptsysc/adpt-adaptive-common.hh
  src/adptsysc/adpt-adaptive-fft.hh
  src/adptsysc/adpt-optimizer-base.hh
  src/adptsysc/adpt-optimizer.hh
  src/adptsysc/adpt-filter.hh
  src/adptsysc/adpt-lms.hh
  src/adptsysc/adpt-projection.hh
  src/adptsysc/adpt-rls.hh
  src/adptsysc/adpt-lattice.hh
  src/adptsysc/adpt-sliding-dct.hh
  src/adptsysc/adpt-fdaf.hh
)

set(ADPT_ADAPTIVE_TEST_SOURCES
  src/adptsysc/adpt-filter-test.cc
  src/adptsysc/adpt-numerics-test.cc
  src/adptsysc/adpt-stream-test.cc
  src/adptsysc/adpt-state-test.cc
  src/adptsysc/adpt-domain-test.cc
)

function(adpt_add_adaptive_tests)
  set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin")

  add_library(adpt_adaptive_filters STATIC
    ${ADPT_ADAPTIVE_HEADERS}
    src/adptsysc/adpt-optimizer.cc
  )
  target_include_directories(adpt_adaptive_filters PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
  )
  target_link_libraries(adpt_adaptive_filters PUBLIC
    Eigen3::Eigen
    nlohmann_json::nlohmann_json
  )
  target_compile_features(adpt_adaptive_filters PUBLIC cxx_std_20)
  target_compile_definitions(adpt_adaptive_filters PUBLIC ${ADPT_DEFS})

  if(ADPT_USE_TSAN)
    target_compile_options(adpt_adaptive_filters PUBLIC -fsanitize=thread)
    target_link_options(adpt_adaptive_filters PUBLIC -fsanitize=thread)
  elseif(ADPT_USE_ASAN)
    target_compile_options(adpt_adaptive_filters PUBLIC -fsanitize=address -fsanitize=undefined)
    target_link_options(adpt_adaptive_filters PUBLIC -fsanitize=address -fsanitize=undefined)
  endif()

  add_executable(adptsysc-adaptive-test ${ADPT_ADAPTIVE_TEST_SOURCES})
  target_link_libraries(adptsysc-adaptive-test PRIVATE
    adpt_adaptive_filters
    GTest::gtest_main
  )

  include(GoogleTest)
  gtest_discover_tests(adptsysc-adaptive-test)
endfunction()
