# Building portable aidevgen engine binaries

A **native** build (`-DGGML_NATIVE=ON`) is fastest on the machine that compiled it, but it may refuse
to start on a different CPU (the `AIDEV_ISA_CHECK` guard stops it cleanly instead of crashing). A
**portable** build compiles every CPU code path as a separate `ggml-cpu-<variant>.dll` and picks the
best one the running CPU supports at startup, so one download works on any x86-64 PC.

These are the exact options used for the released Windows binaries. All three use dynamic backend
loading, build with LibreSSL for working HTTPS (needed for `-hf` downloads), embed the prebuilt
web UI (so the built-in chat page works instead of returning 404), and build the `aidevgen-launcher`
target alongside the usual tools:

```
-DBUILD_SHARED_LIBS=ON -DGGML_NATIVE=OFF -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON
-DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
-DLLAMA_BUILD_LIBRESSL=ON -DLLAMA_USE_PREBUILT_UI=ON
```

## CPU (any x86-64)

Built with clang (LLVM 22) and OpenMP. With MSVC, CMake builds fewer CPU variants.

```bash
cmake -B build-cpu -G Ninja -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ \
  -DBUILD_SHARED_LIBS=ON -DGGML_NATIVE=OFF -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON \
  -DGGML_OPENMP=ON -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_LIBRESSL=ON -DLLAMA_USE_PREBUILT_UI=ON
cmake --build build-cpu --config Release -j --target llama-server llama-cli llama-bench llama-perplexity aidevgen-launcher
```

The build produces 14 CPU variants, from `ggml-cpu-x64.dll` (any x86-64) up to `ggml-cpu-zen4.dll`
and `ggml-cpu-sapphirerapids.dll`. Ship all of them, plus `libomp.dll` from your LLVM install.

## NVIDIA (GTX 10-series through RTX 50-series)

Needs the CUDA Toolkit **12.8 or newer** for RTX 50-series (Blackwell) support. The release was built
with CUDA 12.9 and the MSVC host compiler:

```bash
cmake -B build-cuda -G Ninja -DCMAKE_C_COMPILER=cl -DCMAKE_CXX_COMPILER=cl \
  -DBUILD_SHARED_LIBS=ON -DGGML_NATIVE=OFF -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON \
  -DGGML_CUDA=ON -DGGML_OPENMP=ON -DCMAKE_BUILD_TYPE=Release \
  "-DCMAKE_CUDA_ARCHITECTURES=61-real;70-real;75-real;80-real;86-real;89-real;90-real;100-real;120-real;120-virtual" \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_LIBRESSL=ON -DLLAMA_USE_PREBUILT_UI=ON
cmake --build build-cuda --config Release -j --target llama-server llama-cli llama-bench llama-perplexity aidevgen-launcher
```

CUDA 12.9 automatically compiles `120` as `120a` (Blackwell's arch-specific target). Ship
`cudart64_12.dll`, `cublas64_12.dll` and `cublasLt64_12.dll` from the toolkit next to the binaries;
NVIDIA's license allows redistributing them. Users need an NVIDIA driver recent enough for CUDA
12.x.

## Vulkan (AMD, Intel and NVIDIA GPUs)

Needs the Vulkan SDK (for `glslc` and the headers):

```bash
cmake -B build-vulkan -G Ninja -DCMAKE_C_COMPILER=cl -DCMAKE_CXX_COMPILER=cl \
  -DBUILD_SHARED_LIBS=ON -DGGML_NATIVE=OFF -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON \
  -DGGML_VULKAN=ON -DGGML_OPENMP=ON -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_LIBRESSL=ON -DLLAMA_USE_PREBUILT_UI=ON
cmake --build build-vulkan --config Release -j --target llama-server llama-cli llama-bench llama-perplexity aidevgen-launcher
```

`vulkan-1.dll` comes with the GPU driver and is not shipped.

## Linux (CPU, NVIDIA and Vulkan)

The Linux build uses Docker so the result links against a predictable, old-enough glibc (the
images are based on `ubuntu:22.04`, glibc 2.35) rather than whatever the build host happens to
have. The CPU and Vulkan images build from plain `ubuntu:22.04`; the NVIDIA image builds from an
NVIDIA CUDA devel image for the matching CUDA toolkit version, on the same `ubuntu:22.04` base.
Inside the container, the CMake options are the same as the Windows builds above (same
`-DLLAMA_BUILD_LIBRESSL=ON`, `-DLLAMA_USE_PREBUILT_UI=ON`, `aidevgen-launcher` target, and CUDA
architecture list), built with gcc/g++ instead of clang or MSVC.

Three Linux-specific points:

- **Rpath.** Every binary and shared library is built (or re-tagged after linking) with an
  `$ORIGIN`-relative rpath, so `llama-server`, `aidevgen` and the `.so` files all find each other
  in the same directory they were extracted into, with no `LD_LIBRARY_PATH` needed and no
  dependency on where the tarball was unpacked.
- **No NCCL.** The NVIDIA image does not link NCCL (multi-GPU collective communication) — this
  project only targets a single GPU, and skipping NCCL keeps the image build simpler and the
  shipped `.so` set smaller.
- **Vulkan needs newer packages than Ubuntu 22.04 ships.** The Vulkan image additionally installs
  the LunarG shaderc package (for `glslc`, used to compile the Vulkan shaders) and Vulkan-Headers
  1.4.363, both pulled in from LunarG's own package repository — Ubuntu 22.04's built-in versions
  of both are too old for this build.

The three Linux images are packaged into one `aidevgen-linux-x64.tar.gz`, the same way the three
Windows configurations are combined into one `aidevgen-windows-x64.zip`.

## What was verified

Every release binary was checked against the native build on one machine (Ryzen 9 5900X + RTX 3060
12 GB). The results are in the release notes. Other CPUs and GPUs are expected to work but were not
measured. The Linux build has only been functionally verified in `ubuntu:22.04` containers on that
same machine — no native-Linux speed measurement exists yet.
