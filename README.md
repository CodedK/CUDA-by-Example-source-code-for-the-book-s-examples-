# CUDA by Example (Modernized for CUDA 12 & 13)

[![CUDA Build](https://github.com/CodedK/CUDA-by-Example-source-code-for-the-book-s-examples-/actions/workflows/cuda-build.yml/badge.svg)](https://github.com/CodedK/CUDA-by-Example-source-code-for-the-book-s-examples-/actions/workflows/cuda-build.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/CodedK/CUDA-by-Example-source-code-for-the-book-s-examples-/blob/master/notebooks/CUDA_by_Example_Colab.ipynb)
[![CUDA 12 / 13](https://img.shields.io/badge/CUDA-12%20%7C%2013-76B900?logo=nvidia&logoColor=white)](#book-2010-vs-modern-cuda-1213-cheat-sheet)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](#license-and-attribution)

Official example source code from *CUDA by Example: An Introduction to General-Purpose GPU Programming* by Jason Sanders and Edward Kandrot, updated to compile cleanly on modern **CUDA 12 and CUDA 13** toolkits with a cross-platform **CMake** build system, **headless PPM image export** (no X11/OpenGL needed on servers or WSL2), and a **1-click Google Colab notebook**.

## Visual Output Gallery

All images and animations below were rendered directly from the compiled CUDA executables in this repo using headless export mode:

| [Ch. 4: Julia Set](chapter04/julia_gpu.cu) | [Ch. 5: Wave Ripple](chapter05/ripple.cu) | [Ch. 6: Ray Tracer](chapter06/ray.cu) | [Ch. 7: 2D Heat Transfer](chapter07/heat_2d.cu) |
| :---: | :---: | :---: | :---: |
| ![Julia Set GPU output](docs/images/julia_gpu.png) | ![Ripple animation output](docs/images/ripple.gif) | ![Constant memory ray-traced spheres](docs/images/ray.png) | ![2D heat diffusion using texture objects](docs/images/heat_2d.gif) |

<details>
<summary>More outputs (Ch. 5: Shared Memory Bitmap)</summary>

| [Ch. 5: Shared Memory Synchronization (`shared_bitmap.cu`)](chapter05/shared_bitmap.cu) |
| :---: |
| <img src="docs/images/shared_bitmap.png" alt="Shared memory bitmap output" width="320" /> |

</details>

## Quick Start

### Option 1: Try in Google Colab (No Local GPU Needed)

Click the **Open in Colab** badge above, switch the runtime to **GPU (T4 / L4 / A100)**, and run the notebook [`notebooks/CUDA_by_Example_Colab.ipynb`](notebooks/CUDA_by_Example_Colab.ipynb). It builds the examples in headless mode, runs benchmarks across Chapters 3 through 10, and renders the GPU visuals inline.

### Option 2: Build on Linux / WSL2

```bash
git clone https://github.com/CodedK/CUDA-by-Example-source-code-for-the-book-s-examples-.git
cd CUDA-by-Example-source-code-for-the-book-s-examples-

# Optional: install FreeGLUT for interactive windows + Chapter 8 OpenGL interop
# sudo apt-get install -y freeglut3-dev libgl1-mesa-dev libglu1-mesa-dev

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
```

All compiled executables land in `build/bin/`:

```bash
./build/bin/ch03_enum_gpu
./build/bin/ch05_dot
./build/bin/ch09_hist_gpu_shmem_atomics
```

### Option 3: Headless Mode (SSH GPU Servers, WSL2 Without X11, CI)

Pass `-DCUDA_BY_EXAMPLE_HEADLESS=ON` (or omit FreeGLUT and CMake falls back automatically). All 33 non-interop examples compile with zero OpenGL/GLUT dependencies and write PPM images instead of opening a window:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCUDA_BY_EXAMPLE_HEADLESS=ON
cmake --build build --parallel

# Export a single frame (works in both headless and OpenGL builds)
CUDA_EXAMPLE_OUTPUT=julia.ppm ./build/bin/ch04_julia_gpu
CUDA_EXAMPLE_OUTPUT=ray.ppm   ./build/bin/ch06_ray

# Simulate multiple animation ticks and dump frames
CUDA_EXAMPLE_FRAMES=120 CUDA_EXAMPLE_OUTPUT=heat.ppm ./build/bin/ch07_heat_2d
CUDA_EXAMPLE_FRAMES=44 CUDA_EXAMPLE_FRAME_STRIDE=2 CUDA_EXAMPLE_FRAME_PREFIX=ripple ./build/bin/ch05_ripple
```

### Option 4: Build on Windows (Visual Studio 2022 + CUDA Toolkit)

From an **x64 Native Tools Command Prompt for VS 2022** (with `nvcc` and `cmake` in `PATH`):

```powershell
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
.\build\bin\ch03_enum_gpu.exe
```

CMake links against the bundled `lib/glut64.lib` and copies `bin/glut64.dll` next to the visual executables automatically.

> **Tip:** Override target GPU architectures anytime with `-DCMAKE_CUDA_ARCHITECTURES="86"` (e.g., `75` for Turing, `80`/`86` for Ampere, `89` for Ada, `90` for Hopper). By default CMake targets `native` locally.

## Chapter-by-Chapter Index

| Chapter | Topic | Source Files | Notes |
| :--- | :--- | :--- | :--- |
| **Ch. 3** | Introduction to CUDA C | [`hello_world.cu`](chapter03/hello_world.cu), [`simple_kernel.cu`](chapter03/simple_kernel.cu), [`simple_kernel_params.cu`](chapter03/simple_kernel_params.cu), [`simple_device_call.cu`](chapter03/simple_device_call.cu), [`enum_gpu.cu`](chapter03/enum_gpu.cu), [`set_gpu.cu`](chapter03/set_gpu.cu) | `enum_gpu.cu` updated for CUDA 13 `cudaDeviceGetAttribute` |
| **Ch. 4** | Parallel Programming in CUDA C | [`add_loop_cpu.cu`](chapter04/add_loop_cpu.cu), [`add_loop_gpu.cu`](chapter04/add_loop_gpu.cu), [`add_loop_long.cu`](chapter04/add_loop_long.cu), [`julia_cpu.cu`](chapter04/julia_cpu.cu), [`julia_gpu.cu`](chapter04/julia_gpu.cu) | Visual examples support GLUT or headless PPM export |
| **Ch. 5** | Thread Cooperation | [`add_loop_blocks.cu`](chapter05/add_loop_blocks.cu), [`add_loop_long_blocks.cu`](chapter05/add_loop_long_blocks.cu), [`dot.cu`](chapter05/dot.cu), [`ripple.cu`](chapter05/ripple.cu), [`shared_bitmap.cu`](chapter05/shared_bitmap.cu) | Shared memory, `__syncthreads()`, parallel reduction |
| **Ch. 6** | Constant Memory and Events | [`ray.cu`](chapter06/ray.cu), [`ray_noconst.cu`](chapter06/ray_noconst.cu) | `__constant__` memory vs. global memory timing via `cudaEvent_t` |
| **Ch. 7** | Texture Memory | [`heat.cu`](chapter07/heat.cu), [`heat_2d.cu`](chapter07/heat_2d.cu) | Ported from removed texture references to `cudaTextureObject_t` |
| **Ch. 8** | Graphics Interoperability | [`basic_interop.cu`](chapter08/basic_interop.cu), [`ripple.cu`](chapter08/ripple.cu), [`heat.cu`](chapter08/heat.cu) | Requires OpenGL + GLUT; `heat.cu` ported to texture objects |
| **Ch. 9** | Atomics | [`hist_cpu.cu`](chapter09/hist_cpu.cu), [`hist_gpu_gmem_atomics.cu`](chapter09/hist_gpu_gmem_atomics.cu), [`hist_gpu_shmem_atomics.cu`](chapter09/hist_gpu_shmem_atomics.cu) | Global vs. shared-memory privatized `atomicAdd` |
| **Ch. 10** | Streams | [`copy_timed.cu`](chapter10/copy_timed.cu), [`basic_single_stream.cu`](chapter10/basic_single_stream.cu), [`basic_double_stream.cu`](chapter10/basic_double_stream.cu), [`basic_double_stream_correct.cu`](chapter10/basic_double_stream_correct.cu) | Pinned memory (`cudaHostAlloc`) and dual-stream overlap; updated for CUDA 13 |
| **Ch. 11** | CUDA C on Multiple GPUs | [`time_zero2.cu`](chapter11/time_zero2.cu), [`multidevice.cu`](chapter11/multidevice.cu), [`portable.cu`](chapter11/portable.cu) | Zero-copy & multi-GPU; `multidevice` / `portable` need 2+ GPUs |
| **App. A** | Advanced Atomics | [`lock.h`](appendix_a/lock.h), [`dot.cu`](appendix_a/dot.cu), [`hashtable_cpu.cu`](appendix_a/hashtable_cpu.cu), [`hashtable_gpu.cu`](appendix_a/hashtable_gpu.cu) | Fixed 64-bit `dev_values` allocation bug in `hashtable_gpu.cu` |
| **Common** | Helpers & Bitmap/Anim Headers | [`book.h`](common/book.h), [`cpu_bitmap.h`](common/cpu_bitmap.h), [`cpu_anim.h`](common/cpu_anim.h), [`gpu_anim.h`](common/gpu_anim.h), [`gl_helper.h`](common/gl_helper.h) | Cross-platform threading fix + headless PPM export |

## Book (2010) vs. Modern CUDA (12/13) Cheat Sheet

*CUDA by Example* was published in 2010 for CUDA 3.x. Its mental model (grids, blocks, warps, shared memory, streams, atomics) still holds up well, but several APIs have been deprecated or removed:

| 2010 Book API | Status Today | Modern Replacement | Status in This Repo |
| :--- | :--- | :--- | :--- |
| `texture<float>` / `cudaBindTexture*` / `tex1Dfetch(tex, i)` | **Removed in CUDA 12.0** | `cudaTextureObject_t` + `cudaCreateTextureObject` + `tex1Dfetch<float>(texObj, i)` | Updated in Ch. 7 & Ch. 8 |
| `prop.clockRate`, `prop.deviceOverlap`, `prop.kernelExecTimeoutEnabled` | **Removed in CUDA 13.0** | `cudaDeviceGetAttribute(&val, cudaDevAttr*, dev)` | Updated in Ch. 3 & Ch. 10 |
| `cudaThreadSynchronize()` | **Removed** | `cudaDeviceSynchronize()` | Updated in Ch. 11 |
| `cudaGLSetGLDevice(dev)` | **Deprecated / removed** | `cudaSetDevice(dev)` | Updated in Ch. 8 & `gpu_anim.h` |
| `cudaMalloc(&dev_values, SIZE)` for `void**` | **64-bit OOB bug** | `ELEMENTS * sizeof(void*)` | Fixed in Appendix A |
| Manual `atomicCAS` spin-lock for float sum (`appendix_a/dot.cu`) | **Deadlock-prone** on lockstep warps | Native `atomicAdd(float*, float)` (supported since sm_20) | Kept for book parity; prefer `atomicAdd` in new code |
| Shared-memory tree reduction (`ch05/dot.cu`) | Still works | Warp shuffles (`__shfl_down_sync`) / Cooperative Groups | Kept for book parity |
| Zero-copy `cudaHostAllocMapped` (`ch11`) | Still works | Unified Memory (`cudaMallocManaged`) + `cudaMemPrefetchAsync` | Kept for book parity |

## Authors & Book

<img align="right" src="Pearson_CUDA_BookCover.jpg" alt="CUDA by Example book cover" width="180" />

- **Jason Sanders** worked as a senior software engineer in NVIDIA's CUDA Platform Group, contributing to early CUDA system software releases and the OpenCL 1.0 specification.
- **Edward Kandrot** worked as a senior software engineer on NVIDIA's CUDA Algorithms team after two decades optimizing software at Adobe, Microsoft, Google, and Autodesk.

Original NVIDIA resource page: https://developer.nvidia.com/cuda-example

<br clear="right" />

## License and Attribution

- The original book example source files (`chapter03/` through `chapter11/`, `appendix_a/`, and `common/`) retain NVIDIA Corporation's original copyright headers from *CUDA by Example* (1993-2010).
- The CMake build system, CUDA 12/13 modernization patches, headless PPM export support, Google Colab notebook, CI workflow, and documentation additions are released under the [MIT License](LICENSE).
