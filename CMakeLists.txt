cmake_minimum_required(VERSION 3.24)
project(sparse_kv_codesign LANGUAGES CXX)

find_package(nlohmann_json 3.11.3 QUIET)
if(NOT nlohmann_json_FOUND)
    include(FetchContent)
    FetchContent_Declare(nlohmann_json
        URL https://github.com/nlohmann/json/releases/download/v3.11.3/json.tar.xz
        URL_HASH SHA256=d6c65aca6b1ed68e7a182f4757257b107ae403032760ed6ef121c9d55e81757d)
    FetchContent_MakeAvailable(nlohmann_json)
endif()

add_executable(kv_traffic sim/traffic.cpp)
target_compile_features(kv_traffic PRIVATE cxx_std_17)
set_target_properties(kv_traffic PROPERTIES CXX_EXTENSIONS OFF)
target_link_libraries(kv_traffic PRIVATE nlohmann_json::nlohmann_json)

add_executable(kv_oracle sim/oracle.cpp)
target_compile_features(kv_oracle PRIVATE cxx_std_17)
set_target_properties(kv_oracle PROPERTIES CXX_EXTENSIONS OFF)

include(CTest)
if(BUILD_TESTING)
    add_test(NAME oracle_self_test COMMAND kv_oracle --self-test)
    add_test(NAME traffic_cli COMMAND ${CMAKE_COMMAND}
        -DPROGRAM=$<TARGET_FILE:kv_traffic>
        -DFIXTURE=${CMAKE_CURRENT_SOURCE_DIR}/traces/synthetic_64k.json
        -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/traffic.cmake)
endif()
