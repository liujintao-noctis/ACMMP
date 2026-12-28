find_package(GTest CONFIG REQUIRED)
add_executable(acmmp_tests reconstruction_test.cc level_plan_test.cc view_selection_test.cc config_reader_test.cc)
target_link_libraries(acmmp_tests PRIVATE GTest::gtest_main acmmp_scene_io)
if(ACMMP_ENABLE_CUDA)
  target_compile_definitions(acmmp_tests PRIVATE ACMMP_HAS_CUDA)
endif()
if(ACMMP_HAS_GS_SEED)
  target_sources(acmmp_tests PRIVATE seed_cloud_test.cc)
endif()
include(GoogleTest)
gtest_discover_tests(acmmp_tests)

if(ACMMP_BUILD_TOOLS)
  find_package(Python3 QUIET COMPONENTS Interpreter)
  if(Python3_Interpreter_FOUND)
    if(NOT IS_ABSOLUTE "${CMAKE_INSTALL_LIBDIR}" AND NOT IS_ABSOLUTE "${CMAKE_INSTALL_BINDIR}")
      add_test(NAME Tools.InstalledSdk
               COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/sdk_install_test.py"
                       "${CMAKE_COMMAND}" "${PROJECT_BINARY_DIR}" "$<CONFIG>"
                       "${CMAKE_INSTALL_BINDIR}" "${CMAKE_INSTALL_LIBDIR}")
    endif()
    execute_process(COMMAND "${Python3_EXECUTABLE}" -B -c "import cv2, numpy"
                    RESULT_VARIABLE have_python_modules ERROR_QUIET)
    if(ACMMP_HAS_GS_SEED)
      execute_process(COMMAND "${Python3_EXECUTABLE}" -B -c "import numpy, PIL, scipy.spatial"
                      RESULT_VARIABLE have_seed_modules ERROR_QUIET)
      if(have_seed_modules EQUAL 0)
        add_test(NAME Tools.SeedContract
                 COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/test_validate_seed_bundle.py")
        add_test(NAME Tools.SeedCli
                 COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/seed_cli_test.py"
                         "$<TARGET_FILE:acmmp_select_views>" "$<TARGET_FILE:acmmp_post_cloud>"
                         "$<TARGET_FILE:acmmp_reconstruct>")
      endif()
    endif()
    if(have_python_modules EQUAL 0)
      add_test(NAME Tools.EvaluateReconstruction
               COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/evaluate_reconstruction_test.py")
      add_test(NAME Tools.CompareLossless
               COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/test_compare_lossless.py")
      add_test(NAME Tools.AccuracyReplay
               COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/accuracy_replay_test.py"
                       "$<TARGET_FILE:acmmp_replay_fusion>")
    endif()
  endif()
endif()
