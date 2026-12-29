cmake_minimum_required(VERSION 3.22)
project(VideoAnalytics CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

enable_testing()

# The vcpkg debug tree carries ~15 GB of static OpenVINO/gRPC archives; linking them drags 22 GB
# of DWARF through a single-threaded ld. Our own translation units stay -g -O0, the third-party
# imported targets resolve to their Release variants. Safe on Linux — libstdc++ has no separate
# debug runtime — as long as _GLIBCXX_DEBUG stays off.
set(CMAKE_MAP_IMPORTED_CONFIG_DEBUG Release "")

find_package(PkgConfig REQUIRED)
find_package(Protobuf CONFIG REQUIRED)
find_package(gRPC CONFIG REQUIRED)
find_package(spdlog CONFIG REQUIRED)
find_package(OpenVINO CONFIG REQUIRED)

pkg_check_modules(FFMPEG REQUIRED
    libavformat
    libavcodec
    libavutil
    libswscale
    libswresample
)

# ta_roienc, for its decoder and nothing else.
#
# The worker decodes every packet of every watched stream and hands one frame a second to
# inference. Doing that on the video engine instead of the CPU is the same problem media_server
# already solved, so the implementation is shared rather than written a second time here -- see
# ta_roienc/include/ta_roienc/decoder.h. Everything encoder-shaped is switched off: this program
# produces no video, and the components that do would drag libx264, libx265 and the whole
# engine registry onto a link line that has no use for them.
set(TA_ROIENC_BUILD_TESTS         OFF CACHE BOOL "" FORCE)
set(TA_ROIENC_BUILD_TRANSCODER    OFF CACHE BOOL "" FORCE)
set(TA_ROIENC_BUILD_ENGINE_X264   OFF CACHE BOOL "" FORCE)
set(TA_ROIENC_BUILD_ENGINE_X265   OFF CACHE BOOL "" FORCE)
set(TA_ROIENC_INSTALL             OFF CACHE BOOL "" FORCE)
set(TA_ROIENC_BUILD_DECODE        ON  CACHE BOOL "" FORCE)
add_subdirectory(ta_roienc)

set(ANALYTICS_PROTO_FILE ${CMAKE_CURRENT_SOURCE_DIR}/proto/analytics.proto)
# ta_vms' contract, vendored. Only the client half is generated here — this repository never
# serves it, it drives it for the offline ROI pass.
set(ROI_TRANSCODE_PROTO_FILE ${CMAKE_CURRENT_SOURCE_DIR}/proto/roi_transcode.proto)
# Served here: offline per-frame analysis of a file (decoded frames + objects). Separate from the
# live-watch contract so batch consumers can evolve without touching what ta_vms depends on.
set(FRAME_ANALYSIS_PROTO_FILE ${CMAKE_CURRENT_SOURCE_DIR}/proto/frame_analysis.proto)

set(SOURCES
    main.cpp
    logging.h
    ffmpeg_log.cpp
    ffmpeg_log.h
    watch_manager.cpp
    watch_manager.h
    crop_encoder.cpp
    crop_encoder.h

    grpc_layer/analytics_service_impl.cpp
    grpc_layer/analytics_service_impl.h
    grpc_layer/dapr_auth.h
    grpc_layer/detection_queue.cpp
    grpc_layer/detection_queue.h
    grpc_layer/frame_analysis_service_impl.cpp
    grpc_layer/frame_analysis_service_impl.h

    interfaces/av_deleters.h
    interfaces/media_packet.h
    interfaces/media_sink.h
    interfaces/sink_container.h
    interfaces/reader.h

    reader/file_reader.cpp
    reader/file_reader.h
    reader/rtsp_reader.cpp
    reader/rtsp_reader.h

    roi/file_analyzer.cpp
    roi/file_analyzer.h
    roi/roi_file_job.cpp
    roi/roi_file_job.h
    roi/roi_stream_client.cpp
    roi/roi_stream_client.h

    sink_container/sink_container_impl.cpp
    sink_container/sink_container_impl.h

    inference/detection.h
    inference/frame_sampler.cpp
    inference/frame_sampler.h
    inference/inference_worker.cpp
    inference/inference_worker.h
    inference/primary_detector.cpp
    inference/primary_detector.h
    inference/face_detector.cpp
    inference/face_detector.h
    inference/plate_detector.cpp
    inference/plate_detector.h
    inference/plate_ocr.cpp
    inference/plate_ocr.h
    inference/tracker.cpp
    inference/tracker.h
    inference/appearance_embedder.cpp
    inference/appearance_embedder.h
    inference/pipeline.cpp
    inference/pipeline.h
    inference/global_motion.cpp
    inference/global_motion.h
    inference/event_cadence.cpp
    inference/event_cadence.h
)

add_executable(analytics-worker ${SOURCES})

protobuf_generate(
    TARGET analytics-worker
    IMPORT_DIRS ${CMAKE_CURRENT_SOURCE_DIR}/proto
    PROTOS ${ANALYTICS_PROTO_FILE}
)

protobuf_generate(
    TARGET analytics-worker
    LANGUAGE grpc
    IMPORT_DIRS ${CMAKE_CURRENT_SOURCE_DIR}/proto
    PROTOS ${ANALYTICS_PROTO_FILE}
    PLUGIN protoc-gen-grpc=$<TARGET_FILE:gRPC::grpc_cpp_plugin>
    GENERATE_EXTENSIONS .grpc.pb.cc .grpc.pb.h
)

protobuf_generate(
    TARGET analytics-worker
    IMPORT_DIRS ${CMAKE_CURRENT_SOURCE_DIR}/proto
    PROTOS ${FRAME_ANALYSIS_PROTO_FILE}
)

protobuf_generate(
    TARGET analytics-worker
    LANGUAGE grpc
    IMPORT_DIRS ${CMAKE_CURRENT_SOURCE_DIR}/proto
    PROTOS ${FRAME_ANALYSIS_PROTO_FILE}
    PLUGIN protoc-gen-grpc=$<TARGET_FILE:gRPC::grpc_cpp_plugin>
    GENERATE_EXTENSIONS .grpc.pb.cc .grpc.pb.h
)

protobuf_generate(
    TARGET analytics-worker
    IMPORT_DIRS ${CMAKE_CURRENT_SOURCE_DIR}/proto
    PROTOS ${ROI_TRANSCODE_PROTO_FILE}
)

protobuf_generate(
    TARGET analytics-worker
    LANGUAGE grpc
    IMPORT_DIRS ${CMAKE_CURRENT_SOURCE_DIR}/proto
    PROTOS ${ROI_TRANSCODE_PROTO_FILE}
    PLUGIN protoc-gen-grpc=$<TARGET_FILE:gRPC::grpc_cpp_plugin>
    GENERATE_EXTENSIONS .grpc.pb.cc .grpc.pb.h
)

target_include_directories(analytics-worker
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_BINARY_DIR}
        ${FFMPEG_INCLUDE_DIRS}
)

target_link_directories(analytics-worker PRIVATE ${FFMPEG_LIBRARY_DIRS})

target_link_libraries(analytics-worker
    PRIVATE
    ta_roienc_decode
    ${FFMPEG_LIBRARIES}
    protobuf::libprotobuf
    gRPC::grpc
    gRPC::grpc++
    spdlog::spdlog
    openvino::runtime
)

# openvino::openvino_intel_cpu_plugin only exists on static-plugin OpenVINO builds (e.g. vcpkg's,
# where it is a STATIC IMPORTED target). A shared OpenVINO — the pip/apt packages — loads the CPU
# plugin at runtime via plugins.xml and never declares the target at all, so referencing it
# unconditionally fails at generate time. Guard on the target instead of on the toolchain.
if(TARGET openvino::openvino_intel_cpu_plugin)
  target_link_libraries(analytics-worker PRIVATE openvino::openvino_intel_cpu_plugin)

  # Static OpenVINO plugins rely on linker pulling object files with registration
  # symbols; --whole-archive prevents silent zero-output inference at runtime (this was the
  # root cause of YOLOv11's C2PSA attention MatMul crashing while YOLOv8's plain conv blocks
  # happened to link fine without it).
  if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" OR CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
    target_link_options(analytics-worker PRIVATE
      "LINKER:--whole-archive"
      "$<TARGET_FILE:openvino::openvino_intel_cpu_plugin>"
      "LINKER:--no-whole-archive"
    )
  endif()
else()
  message(STATUS "OpenVINO CPU plugin is shared (loaded at runtime) — skipping --whole-archive link")
endif()

# The same for the iGPU, so ANALYTICS_DEVICE=GPU has a plugin to find. Inference is what this
# service actually spends its time on -- decode moved to the video engine and turned out to be
# noise beside it -- and the same chip that decodes can run the models.
#
# Linking it is not using it: the plugin talks to the GPU through OpenCL, so the *host* needs
# Intel's compute runtime (intel-opencl-icd) as well. Without it there is no OpenCL device at all
# and the plugin has nothing to bind to -- which is why the runtime image installs it and why a
# device that was asked for and did not open is a startup failure rather than a stub.
if(TARGET openvino::openvino_intel_gpu_plugin)
  target_link_libraries(analytics-worker PRIVATE openvino::openvino_intel_gpu_plugin)
  if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" OR CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
    target_link_options(analytics-worker PRIVATE
      "LINKER:--whole-archive"
      "$<TARGET_FILE:openvino::openvino_intel_gpu_plugin>"
      "LINKER:--no-whole-archive"
    )
  endif()
else()
  message(STATUS "OpenVINO GPU plugin not present in this build — ANALYTICS_DEVICE=GPU will refuse")
endif()

target_compile_definitions(analytics-worker PRIVATE _CRT_SECURE_NO_WARNINGS)

target_compile_options(analytics-worker PRIVATE
    $<$<CXX_COMPILER_ID:GNU>:-Wall -Wextra>
    $<$<CXX_COMPILER_ID:Clang>:-Wall -Wextra>
    $<$<CXX_COMPILER_ID:MSVC>:/W4>
)

# Keep our own DWARF in .dwo files instead of copying it into the executable at link time.
target_compile_options(analytics-worker PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang>:-gsplit-dwarf>
)

# The candidate-frame policy is pure standard library, so its test needs no OpenVINO, gRPC or
# models; Dockerfile runs ctest after the build so it is part of the image CI too.
add_executable(event_cadence_test
    tests/event_cadence_test.cpp
    inference/event_cadence.cpp
)
target_include_directories(event_cadence_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_options(event_cadence_test PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang>:-Wall -Wextra>
)
add_test(NAME event_cadence COMMAND event_cadence_test)
