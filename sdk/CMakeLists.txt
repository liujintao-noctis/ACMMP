# One relocatable package, installed from the same targets used by in-tree tests.
set(CMAKE_INSTALL_DEFAULT_COMPONENT_NAME acmmp_sdk)
set(sdk_targets acmmp)
if(ACMMP_BUILD_TOOLS)
  list(APPEND sdk_targets acmmp_reconstruct acmmp_select_views acmmp_replay_fusion
       ACMMP acmmp_select acmmp_refuse)
  install(TARGETS acmmp_reconstruct acmmp_select_views acmmp_replay_fusion
          ACMMP acmmp_select acmmp_refuse RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
  install(PROGRAMS ${PROJECT_SOURCE_DIR}/benchmarks/acmmp_benchmark DESTINATION ${CMAKE_INSTALL_BINDIR})
  install(DIRECTORY ${PROJECT_SOURCE_DIR}/tools DESTINATION ${CMAKE_INSTALL_DATADIR}/acmmp FILES_MATCHING PATTERN "*.py")
  install(FILES ${PROJECT_SOURCE_DIR}/examples/reconstruct_from_memory.cc
                ${PROJECT_SOURCE_DIR}/examples/select_from_memory.cc
          DESTINATION ${CMAKE_INSTALL_DATADIR}/acmmp/examples)
endif()

set(package_dir ${CMAKE_INSTALL_LIBDIR}/cmake/ACMMP)
configure_package_config_file(${PROJECT_SOURCE_DIR}/cmake/ACMMPConfig.cmake.in
  ${CMAKE_CURRENT_BINARY_DIR}/ACMMPConfig.cmake INSTALL_DESTINATION ${package_dir})
write_basic_package_version_file(${CMAKE_CURRENT_BINARY_DIR}/ACMMPConfigVersion.cmake
  COMPATIBILITY SameMajorVersion)
install(TARGETS acmmp EXPORT ACMMPTargets LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(EXPORT ACMMPTargets NAMESPACE ACMMP:: DESTINATION ${package_dir})
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/ACMMPConfig.cmake
  ${CMAKE_CURRENT_BINARY_DIR}/ACMMPConfigVersion.cmake DESTINATION ${package_dir})
install(DIRECTORY ${PROJECT_SOURCE_DIR}/include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(DIRECTORY ${PROJECT_SOURCE_DIR}/config ${PROJECT_SOURCE_DIR}/docs DESTINATION ${CMAKE_INSTALL_DATADIR}/acmmp)
install(FILES ${PROJECT_SOURCE_DIR}/LICENSE ${PROJECT_SOURCE_DIR}/RELEASE.md
        DESTINATION ${CMAKE_INSTALL_DATADIR}/acmmp)
install(FILES README.md DESTINATION .)
if(ACMMP_ENABLE_CUDA)
  install(FILES "${PROJECT_BINARY_DIR}/cuda-build.txt" DESTINATION ${CMAKE_INSTALL_DATADIR}/acmmp)
endif()

add_custom_target(acmmp_sdk
  COMMAND ${CMAKE_COMMAND} --install "${PROJECT_BINARY_DIR}"
          --component acmmp_sdk --prefix "${PROJECT_BINARY_DIR}/sdk-package" --config "$<CONFIG>"
  DEPENDS ${sdk_targets}
  COMMENT "Install the ACMMP SDK into the build tree"
  VERBATIM)

if(ACMMP_ENABLE_CUDA)
  find_program(ACMMP_CUOBJDUMP NAMES cuobjdump HINTS "${CUDAToolkit_BIN_DIR}")
  if(ACMMP_CUOBJDUMP)
    add_custom_target(acmmp_verify_cuda_sdk
      COMMAND ${CMAKE_COMMAND}
              "-DARCHITECTURES=${acmmp_cuda_architectures}"
              "-DCUOBJDUMP=${ACMMP_CUOBJDUMP}"
              "-DSDK_LIBRARY=${PROJECT_BINARY_DIR}/sdk-package/${CMAKE_INSTALL_LIBDIR}/$<TARGET_FILE_NAME:acmmp>"
              -P "${PROJECT_SOURCE_DIR}/cmake/VerifyCudaSdk.cmake"
      DEPENDS acmmp_sdk
      COMMENT "Verify cubin and PTX coverage in the packaged SDK"
      VERBATIM)
  endif()
endif()
