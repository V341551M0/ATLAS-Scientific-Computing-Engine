find_package(GTest CONFIG QUIET)
if(NOT GTest_FOUND)
    include(FetchContent)
    FetchContent_Declare(
        googletest
        GIT_REPOSITORY https://github.com/google/googletest.git
        GIT_TAG v1.14.0
        GIT_SHALLOW TRUE
    )
    set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(googletest)
endif()

add_executable(atlas_tests
    unit/core_version_test.cpp
    unit/core_error_test.cpp
    unit/core_format_test.cpp
    unit/core_logger_test.cpp
    unit/core_config_test.cpp
    unit/math_foundation_test.cpp
    unit/math_complex_interval_test.cpp
    unit/linear_algebra_vector_matrix_test.cpp
    unit/linear_algebra_decomposition_test.cpp
    unit/linear_algebra_systems_test.cpp
    unit/linear_algebra_sparse_test.cpp
    unit/calculus_differentiation_test.cpp
    unit/calculus_integration_test.cpp
    unit/calculus_multivariable_test.cpp
    unit/numerical_roots_test.cpp
    unit/numerical_interpolation_test.cpp
    unit/numerical_least_squares_test.cpp
    unit/statistics_descriptive_test.cpp
    unit/statistics_distributions_test.cpp
    unit/optimization_test.cpp
    unit/differential_equations_ode_test.cpp
    unit/differential_equations_pde_test.cpp
    unit/signal_processing_test.cpp
    unit/geometry_test.cpp
    unit/graph_test.cpp
    unit/simulation_test.cpp
    unit/data_analysis_test.cpp
    unit/benchmark_test.cpp
    unit/experiment_test.cpp
)
target_link_libraries(atlas_tests PRIVATE ${ATLAS_LIBRARIES} GTest::gtest_main)

include(GoogleTest)
gtest_discover_tests(atlas_tests DISCOVERY_TIMEOUT 30)
