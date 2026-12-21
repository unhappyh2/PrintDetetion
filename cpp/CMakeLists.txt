cmake_minimum_required(VERSION 3.20)
project(roi_detector LANGUAGES CXX)
include(CTest)
set(XFVISION_ROOT "" CACHE PATH "Optional Windows XFVision checkout providing OpenCV 4.13")
if(WIN32 AND XFVISION_ROOT)
    set(OpenCV_INCLUDE_DIRS "${XFVISION_ROOT}/3rdParty/opencv/build/include")
    set(OpenCV_LIBS optimized "${XFVISION_ROOT}/LIB/opencv_world4130.lib"
                    debug "${XFVISION_ROOT}/LIB/opencv_world4130d.lib")
else()
    find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs OPTIONAL_COMPONENTS geometry)
endif()
set(ORT_ROOT "" CACHE PATH "ONNX Runtime SDK root (include and lib)")
find_path(ORT_INCLUDE_DIR onnxruntime_cxx_api.h HINTS "${ORT_ROOT}/include" PATH_SUFFIXES onnxruntime REQUIRED)
find_library(ORT_LIBRARY NAMES onnxruntime HINTS "${ORT_ROOT}/lib" REQUIRED)

add_library(product_segmenter STATIC
    src/segformer/pipeline.cpp
    src/segformer/postprocess.cpp
    src/segformer/product_segmenter.cpp)
target_compile_features(product_segmenter PUBLIC cxx_std_17)
if(WIN32)
    target_compile_definitions(product_segmenter PRIVATE NOMINMAX)
endif()
target_include_directories(product_segmenter PUBLIC include ${OpenCV_INCLUDE_DIRS} PRIVATE "${ORT_INCLUDE_DIR}")
target_link_libraries(product_segmenter PUBLIC ${OpenCV_LIBS} PRIVATE "${ORT_LIBRARY}")

add_executable(segformer_test app/segformer_test.cpp)
target_link_libraries(segformer_test PRIVATE product_segmenter)

if(BUILD_TESTING)
    add_executable(segmenter_unit_tests ../tests/segformer/segmenter_test.cpp)
    target_include_directories(segmenter_unit_tests PRIVATE src/segformer)
    target_link_libraries(segmenter_unit_tests PRIVATE product_segmenter)
    add_test(NAME product_mask COMMAND segmenter_unit_tests "${CMAKE_CURRENT_SOURCE_DIR}/../tests/segformer/pipeline.json")
endif()
