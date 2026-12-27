cmake_minimum_required(VERSION 3.25)
project(BardBridge VERSION 5.4.0 LANGUAGES CXX C)
set(SMTG_ENABLE_VST3_PLUGIN_EXAMPLES OFF CACHE BOOL "")
set(SMTG_ENABLE_VST3_HOSTING_EXAMPLES ON CACHE BOOL "")
set(SMTG_ENABLE_VSTGUI_SUPPORT OFF CACHE BOOL "")
set(SMTG_CREATE_PLUGIN_LINK OFF CACHE BOOL "")
set(SMTG_RUN_VST_VALIDATOR OFF CACHE BOOL "")
set(SDK_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../runs/vst-sdk" CACHE PATH "Steinberg VST3 SDK")
set(public_sdk_SOURCE_DIR "${SDK_ROOT}/public.sdk")
add_subdirectory("${SDK_ROOT}" sdk)
smtg_add_vst3plugin(BardBridge bridge.cpp "${SDK_ROOT}/public.sdk/source/vst/vstsinglecomponenteffect.cpp")
target_compile_features(BardBridge PRIVATE cxx_std_17)
target_compile_options(BardBridge PRIVATE /utf-8)
target_link_libraries(BardBridge PRIVATE sdk shell32 ole32 comctl32 shlwapi uuid comdlg32)


add_custom_target(BardManuals
    COMMAND pwsh -NoProfile -File docs/build.ps1
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/.."
    VERBATIM)
add_dependencies(BardBridge BardManuals)

add_custom_command(TARGET BardBridge POST_BUILD
    COMMAND "${CMAKE_COMMAND}" -E make_directory "$<TARGET_FILE_DIR:BardBridge>/../Resources"
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different
        "${CMAKE_CURRENT_SOURCE_DIR}/../output/pdf/Bard-Bridge-RU.pdf"
        "$<TARGET_FILE_DIR:BardBridge>/../Resources/Bard-Bridge-RU.pdf"
    VERBATIM)
