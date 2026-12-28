find_path(PQXX_INCLUDE_DIR
    NAMES pqxx/pqxx
    PATH_SUFFIXES include
)
find_library(PQXX_LIBRARY
    NAMES pqxx
    PATH_SUFFIXES lib lib/x86_64-linux-gnu
)

if(NOT PQXX_INCLUDE_DIR OR NOT PQXX_LIBRARY)
    message(FATAL_ERROR
        "libpqxx not found. Install libpqxx-dev (or set CMAKE_PREFIX_PATH) "
        "or configure with -DATLAS_ENABLE_DATABASE=OFF.")
endif()

add_library(atlas_pqxx INTERFACE)
target_include_directories(atlas_pqxx INTERFACE ${PQXX_INCLUDE_DIR})
target_link_libraries(atlas_pqxx INTERFACE ${PQXX_LIBRARY})

add_library(atlas_database STATIC
    placeholder.cpp
)
target_include_directories(atlas_database PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../../include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
target_link_libraries(atlas_database PUBLIC atlas_core atlas_pqxx)
