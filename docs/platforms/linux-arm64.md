# Run a local LLM on Linux on ARM: boards and servers

This page is for owners of an ARM board or ARM server that runs Linux. The aidevgen engine is a free local LLM
engine built on llama.cpp. There are four **preview** packages, all compiled by an automatic build. On a build
machine, the plain package was started with a tiny model and the launcher on an ARM machine. The CUDA and
Vulkan packages were started with a tiny model on the processor only. The OpenCL package was never started.
**None of them has been run on a real device of its kind, so you may be the first.** We ourselves have run
only the Windows x64 download (on one PC) and the Linux x64 download (processor only, in an Ubuntu 22.04
container). If you own such a device, please try it and tell us what happened, also when it simply works.

## What to download

| File | What it is for |
|---|---|
| `aidevgen-1.2.7-linux-arm64-PREVIEW.tar.gz` | The processor |
| `aidevgen-1.2.7-linux-arm64-cuda-PREVIEW.tar.gz` | An NVIDIA card through CUDA |
| `aidevgen-1.2.7-linux-arm64-vulkan-PREVIEW.tar.gz` | A card or graphics chip through Vulkan |
| `aidevgen-1.2.7-linux-arm64-opencl-PREVIEW.tar.gz` | Adreno graphics through OpenCL |

All are on the [v1.2.7 release page](https://github.com/aiddevgen-dev/aidevgen-engine/releases/tag/v1.2.7).
Each holds the engine and the launcher.

## Before you start

- A Linux system of the age of Ubuntu 24.04 or newer.
- The OpenMP run-time library (`libgomp1` on Debian and Ubuntu).
- **CUDA:** an NVIDIA driver new enough for CUDA 13.5 (it provides `libcuda.so.1`). The CUDA run-time files
  `libcudart`, `libcublas` and `libcublasLt` are in the package. They stay under NVIDIA's licence terms; the
  notice is in `licenses/NOTICE-NVIDIA-CUDA.txt`. See also `NEEDS-CUDA.txt`.
- **Vulkan:** the Vulkan loader (`libvulkan.so.1`, on Ubuntu the package `libvulkan1`) and a Vulkan driver for
  the graphics chip. See also `NEEDS-VULKAN.txt`.
- **OpenCL:** the package has no separate text about what must be installed for the graphics.
- At least 40 GB of free disk space. The launcher downloads the model on the first start.

## Start it

The files are not inside a folder of their own. Make a new folder, move the downloaded file into it, and type
there (with the name of your file):

```
tar -xzf aidevgen-1.2.7-linux-arm64-PREVIEW.tar.gz
./aidevgen
```

The launcher shows the setup it picked; press Enter to start it. Other things to type:

```
./aidevgen --dothemath
./aidevgen --benchmark
./aidevgen --library cuda
./aidevgen --library vulkan
./aidevgen --library opencl
./aidevgen --where gpu
```

Use the `--library` line that fits your package. On a machine without a desktop, `./aidevgen --no-browser`
starts it without opening a browser.

Without the launcher (Vulkan package):

```
./llama-server --list-devices
./llama-server -m <model file> --device Vulkan0 -ngl 99
```

For more `llama-server` commands see the [usage guide](../usage.md). Each package also holds
`README-UNTESTED.txt`. The name has stayed; please read it.

## What the launcher does with this card

- **Plain package:** the processor does the work.
- **CUDA:** by itself the launcher picks NVIDIA cards or the processor.
- **Vulkan, separate card:** aidevgen uses it by itself.
- **Vulkan, built-in graphics** (they share the memory with the processor): listed as an "untested card type"
  and used when you ask, on a computer with no separate card: `--where gpu` or `--library vulkan`.
- **OpenCL:** the graphics are an "untested card type". Ask with `--library opencl`, or with `--where gpu` on
  a computer with no other usable card.
- Where the graphics share the memory, the whole model goes on the graphics or on the processor, never a part
  on each.
- If the start on an "untested card type" fails, aidevgen goes on with the processor.
- With OpenCL the chat memory stays at 16 bit unless you type `--chat-bits`.

More in the [usage guide](../usage.md#other-card-types-v127).

## Limits we know of

- No graphics card was part of any build machine. The card libraries were compiled, and no real card ran them.
- The launcher in the CUDA, Vulkan and OpenCL packages was not started on a build machine.
- OpenCL cannot compute the weight format of some models on the graphics. Then the processor does the work,
  and aidevgen says so.
- An "untested card type" gets no speed estimate until `--benchmark` has measured it.
- No speed figure is published for ARM. Measure yours with `./aidevgen --benchmark`. What we measured on our
  own PC is under [Measured speed](../../README.md#highlights).

## Tell us what happened

Open the [issue forms](https://github.com/aiddevgen-dev/aidevgen-engine/issues/new/choose) and choose
"I tried a preview build". Please tell us:

- your board or server, its processor, graphics and RAM
- the Linux distribution and its version
- the file you downloaded
- whether it started
- whether the card was used, or the processor did the work
- the file `aidevgen-log.txt`, saved next to the launcher. It can show folder names of your machine, so remove
  what you do not want to share.

A report is welcome also when it simply works. Every report moves a build from "preview" to "tested".

Want this set up on your own hardware, or built into your product? aidevgen builds private AI and on-premise AI deployments: [get in touch](https://aidevgen.org/getintouch/).
