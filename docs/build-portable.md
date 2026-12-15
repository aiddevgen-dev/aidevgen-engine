# Building portable aidevgen engine binaries

A **native** build (`-DGGML_NATIVE=ON`) is fastest on the machine that compiled it, but it may refuse
to start on a different CPU (the `AIDEV_ISA_CHECK` guard stops it cleanly instead of crashing). A
**portable** build compiles every CPU code path as a separate `ggml-cpu-<variant>.dll` and picks the
best one the running CPU supports at startup, so one download works on any x86-64 PC.

These are the exact options used for the released Windows binaries. All three use dynamic backend
loading:

```
-DBUILD_SHARED_LIBS=ON -DGGML_NATIVE=OFF -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON
-DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
```

## CPU (any x86-64)

Built with clang (LLVM 22) and OpenMP. With MSVC, CMake builds fewer CPU variants.

```bash
cmake -B build-cpu -G Ninja -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ \
  -DBUILD_SHARED_LIBS=ON -DGGML_NATIVE=OFF -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON \
  -DGGML_OPENMP=ON -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
cmake --build build-cpu --config Release -j --target llama-server llama-cli llama-bench llama-perplexity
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
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
cmake --build build-cuda --config Release -j --target llama-server llama-cli llama-bench llama-perplexity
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
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
cmake --build build-vulkan --config Release -j --target llama-server llama-cli llama-bench llama-perplexity
```

`vulkan-1.dll` comes with the GPU driver and is not shipped.

## What was verified

Every release binary was checked against the native build on one machine (Ryzen 9 5900X + RTX 3060
12 GB). The results are in the release notes. Other CPUs and GPUs are expected to work but were not
measured.
