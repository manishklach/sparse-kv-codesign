execute_process(COMMAND "${PROGRAM}" "${FIXTURE}"
    RESULT_VARIABLE status OUTPUT_VARIABLE result ERROR_VARIABLE error)
if(NOT status EQUAL 0)
    message(FATAL_ERROR "Synthetic trace failed: ${error}")
endif()

set(modes dense_fp8 dense_nvfp4 sparse_nvfp4)
set(totals 12294967296 10415919104 8374865920)
foreach(mode expected IN ZIP_LISTS modes totals)
    string(JSON actual GET "${result}" total_read_bytes "${mode}")
    if(NOT actual STREQUAL expected)
        message(FATAL_ERROR "${mode}: expected ${expected}, got ${actual}")
    endif()
endforeach()

function(check_trace name pages weights fp8_bytes expected_status expected_output)
    set(path "${CMAKE_CURRENT_BINARY_DIR}/${name}.json")
    file(WRITE "${path}"
        "{\"schema_version\":1,\"page_count\":4,\"selected_page_ids\":${pages},"
        "\"weight_read_bytes\":${weights},\"fp8_page_bytes\":${fp8_bytes},"
        "\"nvfp4_page_bytes\":12,\"metadata_bytes_per_page\":0}")
    execute_process(COMMAND "${PROGRAM}" "${path}"
        RESULT_VARIABLE status OUTPUT_VARIABLE result ERROR_VARIABLE error)
    if(NOT status EQUAL expected_status OR
       NOT "${result}${error}" MATCHES "${expected_output}")
        message(FATAL_ERROR "${name}: exit ${status}, output ${result}${error}")
    endif()
endfunction()

check_trace(empty "[]" 0 20 0 "byte_ratio.*null")
check_trace(duplicate "[1,1]" 100 20 2 "in range and unique")
check_trace(out_of_range "[4]" 100 20 2 "in range and unique")
check_trace(boolean "[true]" 100 20 2 "unsigned integer")
check_trace(overflow "[]" 0 18446744073709551615 2 "exceeds 64-bit range")
