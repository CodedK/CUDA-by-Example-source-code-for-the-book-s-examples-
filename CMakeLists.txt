cmake_minimum_required(VERSION 3.18)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    if(DEFINED ENV{CI})
        set(CMAKE_CUDA_ARCHITECTURES 75 80 86 89)
    elseif(CMAKE_VERSION VERSION_GREATER_EQUAL "3.24")
        set(CMAKE_CUDA_ARCHITECTURES native)
    else()
        set(CMAKE_CUDA_ARCHITECTURES 75 80 86)
    endif()
endif()

project(CUDA_by_Example LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

option(CUDA_BY_EXAMPLE_HEADLESS
       "Build visual examples in headless PPM export mode (no OpenGL/GLUT required)"
       OFF)

find_package(Threads REQUIRED)

set(HAS_GL_GLUT OFF)
if(NOT CUDA_BY_EXAMPLE_HEADLESS)
    if(WIN32)
        if(CMAKE_SIZEOF_VOID_P EQUAL 8 AND EXISTS "${CMAKE_SOURCE_DIR}/lib/glut64.lib")
            set(HAS_GL_GLUT ON)
            set(WIN_GLUT_DLL "${CMAKE_SOURCE_DIR}/bin/glut64.dll")
        elseif(CMAKE_SIZEOF_VOID_P EQUAL 4 AND EXISTS "${CMAKE_SOURCE_DIR}/lib/glut32.lib")
            set(HAS_GL_GLUT ON)
            set(WIN_GLUT_DLL "${CMAKE_SOURCE_DIR}/bin/glut32.dll")
        endif()
    else()
        find_package(OpenGL QUIET)
        find_package(GLUT QUIET)
        if(OpenGL_FOUND AND GLUT_FOUND)
            set(HAS_GL_GLUT ON)
        endif()
    endif()
endif()

if(CUDA_BY_EXAMPLE_HEADLESS)
    message(STATUS "CUDA by Example: building in HEADLESS mode (PPM image export, no OpenGL/GLUT)")
elseif(HAS_GL_GLUT)
    message(STATUS "CUDA by Example: OpenGL + GLUT enabled (all 36 examples, including Chapter 8 GL interop)")
else()
    message(STATUS "CUDA by Example: OpenGL/GLUT not found — falling back to HEADLESS mode (Chapter 8 GL interop skipped)")
endif()

function(add_cuda_example target_name src_file)
    add_executable(${target_name} "${src_file}")
    target_include_directories(${target_name} PRIVATE "${CMAKE_SOURCE_DIR}/common")
    if(MSVC)
        target_compile_definitions(${target_name} PRIVATE _CRT_SECURE_NO_WARNINGS)
    endif()
    set_target_properties(${target_name} PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    )
endfunction()

function(add_cuda_visual_example target_name src_file)
    add_cuda_example(${target_name} "${src_file}")
    if(HAS_GL_GLUT)
        if(WIN32)
            target_link_directories(${target_name} PRIVATE "${CMAKE_SOURCE_DIR}/lib")
            target_link_libraries(${target_name} PRIVATE opengl32)
            if(DEFINED WIN_GLUT_DLL AND EXISTS "${WIN_GLUT_DLL}")
                add_custom_command(TARGET ${target_name} POST_BUILD
                    COMMAND ${CMAKE_COMMAND} -E copy_if_different
                        "${WIN_GLUT_DLL}"
                        "$<TARGET_FILE_DIR:${target_name}>"
                )
            endif()
        else()
            target_link_libraries(${target_name} PRIVATE OpenGL::GL GLUT::GLUT)
            if(TARGET OpenGL::GLU)
                target_link_libraries(${target_name} PRIVATE OpenGL::GLU)
            endif()
        endif()
    else()
        target_compile_definitions(${target_name} PRIVATE CUDA_BY_EXAMPLE_HEADLESS)
    endif()
endfunction()

# ---------------------------------------------------------------------------
# Core CUDA examples (no graphics dependency)
# ---------------------------------------------------------------------------
add_cuda_example(ch03_hello_world              chapter03/hello_world.cu)
add_cuda_example(ch03_simple_kernel            chapter03/simple_kernel.cu)
add_cuda_example(ch03_simple_kernel_params     chapter03/simple_kernel_params.cu)
add_cuda_example(ch03_simple_device_call       chapter03/simple_device_call.cu)
add_cuda_example(ch03_enum_gpu                 chapter03/enum_gpu.cu)
add_cuda_example(ch03_set_gpu                  chapter03/set_gpu.cu)

add_cuda_example(ch04_add_loop_cpu             chapter04/add_loop_cpu.cu)
add_cuda_example(ch04_add_loop_gpu             chapter04/add_loop_gpu.cu)
add_cuda_example(ch04_add_loop_long            chapter04/add_loop_long.cu)

add_cuda_example(ch05_add_loop_blocks          chapter05/add_loop_blocks.cu)
add_cuda_example(ch05_add_loop_long_blocks     chapter05/add_loop_long_blocks.cu)
add_cuda_example(ch05_dot                      chapter05/dot.cu)

add_cuda_example(ch09_hist_cpu                 chapter09/hist_cpu.cu)
add_cuda_example(ch09_hist_gpu_gmem_atomics    chapter09/hist_gpu_gmem_atomics.cu)
add_cuda_example(ch09_hist_gpu_shmem_atomics   chapter09/hist_gpu_shmem_atomics.cu)

add_cuda_example(ch10_copy_timed                   chapter10/copy_timed.cu)
add_cuda_example(ch10_basic_single_stream          chapter10/basic_single_stream.cu)
add_cuda_example(ch10_basic_double_stream          chapter10/basic_double_stream.cu)
add_cuda_example(ch10_basic_double_stream_correct  chapter10/basic_double_stream_correct.cu)

add_cuda_example(ch11_time_zero2               chapter11/time_zero2.cu)
add_cuda_example(ch11_multidevice              chapter11/multidevice.cu)
target_link_libraries(ch11_multidevice PRIVATE Threads::Threads)
add_cuda_example(ch11_portable                 chapter11/portable.cu)
target_link_libraries(ch11_portable PRIVATE Threads::Threads)

add_cuda_example(appendix_a_dot                appendix_a/dot.cu)
add_cuda_example(appendix_a_hashtable_cpu      appendix_a/hashtable_cpu.cu)
add_cuda_example(appendix_a_hashtable_gpu      appendix_a/hashtable_gpu.cu)

# ---------------------------------------------------------------------------
# Visual examples (interactive OpenGL/GLUT or headless PPM export)
# ---------------------------------------------------------------------------
add_cuda_visual_example(ch04_julia_cpu         chapter04/julia_cpu.cu)
add_cuda_visual_example(ch04_julia_gpu         chapter04/julia_gpu.cu)
add_cuda_visual_example(ch05_ripple            chapter05/ripple.cu)
add_cuda_visual_example(ch05_shared_bitmap     chapter05/shared_bitmap.cu)
add_cuda_visual_example(ch06_ray               chapter06/ray.cu)
add_cuda_visual_example(ch06_ray_noconst       chapter06/ray_noconst.cu)
add_cuda_visual_example(ch07_heat              chapter07/heat.cu)
add_cuda_visual_example(ch07_heat_2d           chapter07/heat_2d.cu)

# ---------------------------------------------------------------------------
# Chapter 8: OpenGL-CUDA Graphics Interoperability (requires OpenGL + GLUT)
# ---------------------------------------------------------------------------
if(HAS_GL_GLUT)
    add_cuda_visual_example(ch08_basic_interop chapter08/basic_interop.cu)
    add_cuda_visual_example(ch08_ripple        chapter08/ripple.cu)
    add_cuda_visual_example(ch08_heat          chapter08/heat.cu)
endif()
