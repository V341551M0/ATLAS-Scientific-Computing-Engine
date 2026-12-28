cmake_minimum_required(VERSION 3.24)

project(ATLAS
    VERSION 0.1.0
    DESCRIPTION "ATLAS Scientific Computing Engine"
    LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

include(GNUInstallDirs)
include(CTest)

option(ATLAS_BUILD_TESTS "Build ATLAS tests" ON)
option(ATLAS_ENABLE_DATABASE "Build PostgreSQL persistence support" ON)
option(ATLAS_WARNINGS_AS_ERRORS "Treat compiler warnings as errors" OFF)
option(ATLAS_ENABLE_SANITIZERS "Enable address and undefined behavior sanitizers" OFF)

add_library(atlas_options INTERFACE)
target_compile_options(atlas_options INTERFACE
    -Wall
    -Wextra
    -Wpedantic
    -Wshadow
    -Wnon-virtual-dtor
    -Wcast-align
    -Wunused
    -Woverloaded-virtual
    -Wnull-dereference
    -Wdouble-promotion
    $<$<BOOL:${ATLAS_WARNINGS_AS_ERRORS}>:-Werror>
)
target_compile_definitions(atlas_options INTERFACE
    ATLAS_VERSION="${PROJECT_VERSION}"
)
if(ATLAS_ENABLE_SANITIZERS)
    target_compile_options(atlas_options INTERFACE -fsanitize=address,undefined -fno-omit-frame-pointer)
    target_link_options(atlas_options INTERFACE -fsanitize=address,undefined)
endif()

find_package(Threads REQUIRED)

add_library(atlas_core STATIC
    src/core/version.cpp
    src/core/error.cpp
    src/core/format.cpp
    src/core/logger.cpp
    src/core/config.cpp
)
target_include_directories(atlas_core PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
target_link_libraries(atlas_core PUBLIC atlas_options Threads::Threads)

add_library(atlas_math STATIC
    src/math/elementary.cpp
    src/math/complex.cpp
    src/math/interval.cpp
)
target_link_libraries(atlas_math PUBLIC atlas_core)

add_library(atlas_linear_algebra STATIC
    src/linear_algebra/vector.cpp
    src/linear_algebra/matrix.cpp
    src/linear_algebra/decomposition.cpp
    src/linear_algebra/linear_systems.cpp
    src/linear_algebra/sparse.cpp
)
target_link_libraries(atlas_linear_algebra PUBLIC atlas_math)

add_library(atlas_calculus STATIC
    src/calculus/differentiation.cpp
    src/calculus/integration.cpp
    src/calculus/multivariable.cpp
)
target_link_libraries(atlas_calculus PUBLIC atlas_linear_algebra)

add_library(atlas_numerical_methods STATIC
    src/numerical_methods/roots.cpp
    src/numerical_methods/interpolation.cpp
    src/numerical_methods/least_squares.cpp
)
target_link_libraries(atlas_numerical_methods PUBLIC atlas_linear_algebra)

add_library(atlas_statistics STATIC
    src/statistics/descriptive.cpp
    src/statistics/distributions.cpp
)
target_link_libraries(atlas_statistics PUBLIC atlas_linear_algebra)

add_library(atlas_optimization STATIC
    src/optimization/optimization.cpp
)
target_link_libraries(atlas_optimization PUBLIC atlas_linear_algebra)

add_library(atlas_differential_equations STATIC
    src/differential_equations/ode.cpp
    src/differential_equations/pde.cpp
)
target_link_libraries(atlas_differential_equations PUBLIC atlas_linear_algebra)

add_library(atlas_signal_processing STATIC
    src/signal_processing/signal_processing.cpp
)
target_link_libraries(atlas_signal_processing PUBLIC atlas_core)

add_library(atlas_geometry STATIC
    src/geometry/geometry.cpp
)
target_link_libraries(atlas_geometry PUBLIC atlas_core)

add_library(atlas_graph STATIC
    src/graph/graph.cpp
)
target_link_libraries(atlas_graph PUBLIC atlas_core)

add_library(atlas_simulation STATIC
    src/simulation/simulation.cpp
)
target_link_libraries(atlas_simulation PUBLIC atlas_core)

add_library(atlas_data_analysis STATIC
    src/data_analysis/data_analysis.cpp
)
target_link_libraries(atlas_data_analysis PUBLIC atlas_core atlas_linear_algebra
    atlas_numerical_methods)

add_library(atlas_benchmark STATIC
    src/benchmark/benchmark.cpp
)
target_link_libraries(atlas_benchmark PUBLIC atlas_core)

add_library(atlas_experiment STATIC
    src/experiment/experiment.cpp
)
target_link_libraries(atlas_experiment PUBLIC atlas_core)

add_executable(atlas src/cli/main.cpp)
target_link_libraries(atlas PRIVATE atlas_calculus atlas_numerical_methods atlas_statistics
    atlas_optimization atlas_differential_equations atlas_signal_processing atlas_geometry
    atlas_graph atlas_simulation atlas_data_analysis atlas_benchmark atlas_experiment)

set(ATLAS_LIBRARIES atlas_core atlas_math atlas_linear_algebra atlas_calculus
    atlas_numerical_methods atlas_statistics atlas_optimization
    atlas_differential_equations atlas_signal_processing atlas_geometry atlas_graph
    atlas_simulation atlas_data_analysis atlas_benchmark atlas_experiment)

if(ATLAS_ENABLE_DATABASE)
    add_subdirectory(src/database)
    list(APPEND ATLAS_LIBRARIES atlas_database)
endif()

if(ATLAS_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()

install(TARGETS atlas RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(DIRECTORY include/atlas DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
