# aidevgen: the double-click launcher (detects hardware, runs llama-server, opens the chat page)

set(TARGET aidevgen-launcher)

add_executable(${TARGET}
    launcher-main.cpp
    launcher-core.cpp
    launcher-core.h
    launcher-memory.cpp
    launcher-memory.h
    launcher-detect.cpp
    launcher-detect.h
    launcher-options.cpp
    launcher-options.h
    launcher-ui.cpp
    launcher-ui.h
    launcher-measured.cpp
    launcher-measured.h
    # the plan (v1.2.4): pure C++, compiled in directly, no engine library is linked
    ${CMAKE_CURRENT_SOURCE_DIR}/../../common/aidev-plan.h
    ${CMAKE_CURRENT_SOURCE_DIR}/../../common/aidev-plan-tables.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../../common/aidev-plan-place.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../../common/aidev-plan-rules.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../../common/aidev-plan-measured.cpp
)
set_target_properties(${TARGET} PROPERTIES OUTPUT_NAME aidevgen)

# self-contained: no llama.cpp/ggml library is linked (the GPU list comes from `llama-server
# --list-devices`), so aidevgen runs even when it is started alone, e.g. from inside Explorer's zip view,
# and can say what to do instead of failing on a missing DLL
target_link_libraries(${TARGET} PRIVATE ${CMAKE_THREAD_LIBS_INIT})
if (WIN32)
    target_link_libraries(${TARGET} PRIVATE ws2_32 shell32 ole32)
endif()

# the C/C++ runtime linked in too: on Windows the exe then imports only Windows' own DLLs (the VC++
# runtime DLLs ship in the zip, but the launcher must work without them); on Linux no libstdc++/libgcc_s
if (MSVC OR CMAKE_CXX_SIMULATE_ID STREQUAL "MSVC")
    set_target_properties(${TARGET} PROPERTIES MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
elseif (CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    target_link_options(${TARGET} PRIVATE -static-libstdc++ -static-libgcc)
endif()

target_include_directories(${TARGET} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../common)
target_compile_features(${TARGET} PRIVATE cxx_std_17)

if(LLAMA_TOOLS_INSTALL)
    install(TARGETS ${TARGET} RUNTIME)
endif()
