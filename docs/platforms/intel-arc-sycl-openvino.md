# Run a local LLM on Intel Arc or Intel built-in graphics: Vulkan, SYCL or OpenVINO

This page is for owners of an Intel Arc card or of a processor with Intel graphics. The aidevgen engine is a
free local LLM engine built on llama.cpp. It can use Intel graphics through Vulkan in the normal downloads, or
through SYCL or OpenVINO in preview packages. **We have run none of these ways on Intel graphics.** We have
run the Windows x64 download on one PC with an NVIDIA card (Windows 10, Ryzen 9 5900X, RTX 3060 12 GB, 64 GB
RAM), and the Linux x64 download on the processor only, in an Ubuntu 22.04 container. The four preview
packages were compiled by an automatic build. On a build machine they were started on the processor only,
with a tiny model (the launcher only in the two Windows ones). They have not yet been run on a real device,
so you may be the first. Please try and tell us what happened, also when it simply works.

## What to download

| File | What it is for |
|---|---|
| `aidevgen-windows-x64.zip` | Windows 10/11: Vulkan |
| `aidevgen-linux-x64.tar.gz` | Linux: Vulkan |
| `aidevgen-1.2.7-windows-x64-sycl-PREVIEW.zip` | Windows x64: SYCL (preview) |
| `aidevgen-1.2.7-linux-x64-sycl-PREVIEW.tar.gz` | Linux x64: SYCL (preview) |
| `aidevgen-1.2.7-windows-x64-openvino-PREVIEW.zip` | Windows x64: OpenVINO (preview) |
| `aidevgen-1.2.7-linux-x64-openvino-PREVIEW.tar.gz` | Linux x64: OpenVINO (preview) |

The first two are on the [newest release](https://github.com/aiddevgen-dev/aidevgen-engine/releases/latest)
page, the others on the [v1.2.7 release page](https://github.com/aiddevgen-dev/aidevgen-engine/releases/tag/v1.2.7).

## Before you start

- **Vulkan:** on Windows the normal graphics driver. On Linux, glibc 2.35 or newer, the Vulkan loader and the
  Mesa Vulkan driver (`libvulkan1` and `mesa-vulkan-drivers` on Ubuntu and Debian).
- **The four preview packages:** no file of Intel is in them. Intel gives its kits out free of charge. The
  Linux ones need a system of the age of Ubuntu 24.04 or newer, and `libgomp1`.
- **SYCL on Linux:** the Intel graphics compute run-time (the card driver for Level Zero), the Level Zero
  loader (`libze1`), and the Intel oneAPI run-time: Deep Learning Essentials 2026.2 and oneDNN (the package
  was built with oneDNN 2026.1).
- **SYCL on Windows:** the Intel graphics driver, and Intel's oneAPI run-time files of version 2026.2,
  findable through PATH: the SYCL run-time (`sycl9.dll` and the files it loads), oneMKL, oneDNN and TBB.
- **OpenVINO:** Intel's OpenVINO 2026.5.1 run-time files. The packages were built with
  `openvino_toolkit_ubuntu24_2026.5.1.23908.ab249a03430_x86_64.tgz` (Linux) and
  `openvino_toolkit_windows_2026.5.1.23908.ab249a03430_x86_64.zip` (Windows). `NEEDS-OPENVINO.txt` in the
  package gives the address. For an Intel card or NPU you also need the Intel graphics or NPU driver.
- At least 40 GB of free disk space. The launcher downloads the model on the first start.

## Start it

**Vulkan:** extract the normal download. On Windows double-click `aidevgen.exe`, on Linux type `./aidevgen` in
the `aidevgen` folder. The Linux preview packages have no folder of their own inside, so make a new folder,
move the file into it and type `tar -xzf` with the file name there.

**SYCL on Linux.** Run the first line before you start any program from the folder, also for processor work:

```
source /opt/intel/oneapi/setvars.sh
./aidevgen --library sycl
```

**SYCL on Windows.** Open a command prompt in the extracted folder. First run the file `setvars.bat` of the
installed oneAPI kit (`NEEDS-SYCL.txt` in the package gives the full line), then in the same window:

```
aidevgen.exe --library sycl
```

**OpenVINO.** Unpack Intel's archive. On Linux:

```
source <the unpacked folder>/setupvars.sh
./aidevgen --library openvino
```

On Windows run its `setupvars.bat` in a command prompt, then `aidevgen.exe --library openvino` in the same
window. `aidevgen --benchmark --library openvino` (or `sycl`) measures that setup.

Without the launcher (list the devices; then one line for SYCL, one for OpenVINO on Linux):
```
./llama-server --list-devices
./llama-server -m <model file> --device SYCL0 -ngl 99
GGML_OPENVINO_DEVICE=GPU ./llama-server -m <model file> -ngl 99
```

For OpenVINO on Windows, type `set GGML_OPENVINO_DEVICE=GPU`, list the devices, and give
`--device OPENVINO<number>` with the one that says (selected). The preview packages also hold
`README-UNTESTED.txt`. The name has stayed; please read it.

## What the launcher does with this card

- **Vulkan, card with its own memory:** aidevgen picks between the card and the processor by itself.
- **Vulkan, built-in graphics:** they are an "untested card type" and aidevgen does not pick them by itself.
  Ask with `--library vulkan`, or with `--where gpu` on a PC with no other usable card. The whole model goes
  on the graphics or on the processor, never a part on each. After `--benchmark` has measured such a setup,
  aidevgen can pick it by itself.
- **SYCL and OpenVINO:** listed as an "untested card type", with no speed estimate, and not picked by itself.
  SYCL is used with `--library sycl`, or `--where gpu` on a PC with no other usable card. OpenVINO is used
  only with `--library openvino`. The launcher then sets `GGML_OPENVINO_DEVICE` itself, and a value you set
  by hand is replaced.
- The Windows preview packages also have Vulkan in them (the normal Windows engine without the NVIDIA files).
  Type `--library sycl` or `--library openvino` so that this library is used.
- If the start on the card fails, aidevgen goes on with the processor. The chat memory stays at 16 bit
  through SYCL and OpenVINO unless you type `--chat-bits`. See the [usage guide](../usage.md#other-card-types-v127).

## Limits we know of

- Some card libraries, SYCL and OpenVINO among them, cannot compute the weight format of some models on the
  card. Then the processor does the work, and aidevgen says so.
- The text in the Linux SYCL package warns that, without a graphics card, every program stops with "can not
  find preferred GPU platform". The v1.2.7 release notes say that loading the library no longer stops the
  program. If you still see it, take `libggml-sycl.so` (Windows: `ggml-sycl.dll`) out of the folder to use the
  processor, and tell us.
- No speed figure is published for Intel graphics. See [Measured speed](../../README.md#highlights) and
  measure yours with `aidevgen --benchmark`.

## Tell us what happened

Open the [issue forms](https://github.com/aiddevgen-dev/aidevgen-engine/issues/new/choose). For a preview
package choose "I tried a preview build"; for the normal download "It runs on my PC" or "Something does not
start or is wrong". Tell us your graphics, processor, RAM, system version and the file you downloaded, whether
it started, and whether the graphics were used. Add `aidevgen-log.txt`, saved next to the launcher. It can
show folder names of your PC, so remove what you do not want to share. A report is welcome also when it simply
works. Every report moves a build from "preview" to "tested".

Want this set up on your own hardware, or built into your product? aidevgen builds private AI and on-premise AI deployments: [get in touch](https://aidevgen.org/getintouch/).
