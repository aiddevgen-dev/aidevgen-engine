# Run a local LLM on Windows on ARM (Snapdragon X)

This page is for owners of a Windows PC with an ARM processor, such as a Snapdragon X class one. The aidevgen
engine is a free local LLM engine built on llama.cpp. There are three **preview** packages for these PCs, all
compiled by an automatic build. On an ARM build machine, the plain package was started with a tiny model and
the launcher, and the Vulkan package with a tiny model on the processor only. The OpenCL package was never
started. **None of them has been run on a real device of its kind, so you may be the first.** We ourselves
have run only the Windows x64 download (on one PC) and the Linux x64 download (processor only, in an Ubuntu
22.04 container). If you own such a PC, please try it and tell us what happened, also when it simply works.

## What to download

| File | What it is for |
|---|---|
| `aidevgen-1.2.7-windows-arm64-PREVIEW.zip` | The processor |
| `aidevgen-1.2.7-windows-arm64-vulkan-PREVIEW.zip` | The processor, or graphics through Vulkan |
| `aidevgen-1.2.7-windows-arm64-opencl-PREVIEW.zip` | The processor, or Adreno graphics through OpenCL |

All are on the [v1.2.7 release page](https://github.com/aiddevgen-dev/aidevgen-engine/releases/tag/v1.2.7).
Each holds the engine and the launcher. If you are not sure, try the plain package first.

## Before you start

- A Windows on ARM PC. The programs ask for an ARMv8.7 processor (Snapdragon X class).
- **Vulkan package:** the graphics driver of the PC (it provides `vulkan-1.dll`). If `vcruntime140.dll` is
  not in the folder, install the Microsoft Visual C++ Redistributable for ARM64.
- **Vulkan package:** `NEEDS-VULKAN.txt` lists the files that the card library asks for.
- **OpenCL package:** it has no separate text about what must be installed for the graphics.
- At least 40 GB of free disk space. The launcher downloads the model on the first start.

## Start it

Right-click the zip and choose "Extract All". Open the folder and double-click `aidevgen.exe`. Windows may
show a "Windows protected your PC" screen; the [Windows part](../../README.md#windows) of the front page says
what this means.

In PowerShell, in the folder:

```
.\aidevgen
.\aidevgen --dothemath
.\aidevgen --benchmark
```

With the Vulkan package, to ask for built-in graphics:

```
.\aidevgen --library vulkan
.\aidevgen --where gpu
.\aidevgen --benchmark --library vulkan
```

With the OpenCL package:

```
.\aidevgen --library opencl
.\aidevgen --benchmark --library opencl
```

Without the launcher (Vulkan package):

```
llama-server.exe --list-devices
llama-server.exe -m <model file> --device Vulkan0 -ngl 99
```

Each package also holds `README-UNTESTED.txt`. The name has stayed; please read it.

## What the launcher does with this card

- **Plain package:** the processor does the work.
- **Vulkan, separate graphics card:** aidevgen uses it by itself.
- **Vulkan, built-in graphics** (they share the memory with the processor): listed as an "untested card type"
  and used when you ask, on a PC with no separate card: `--where gpu` or `--library vulkan`.
- **OpenCL:** the graphics are an "untested card type". Ask with `--library opencl`, or with `--where gpu` on
  a PC with no other usable card.
- Where the graphics share the memory, the whole model goes on the graphics or on the processor, never a part
  on each.
- If the start on the graphics fails, aidevgen goes on with the processor.
- An "untested card type" gets no speed estimate and is not picked by itself. After `--benchmark` has measured
  such a setup, the measured speed is shown and aidevgen can pick it.
- With OpenCL the chat memory stays at 16 bit unless you type `--chat-bits`.

More in the [usage guide](../usage.md#other-card-types-v127).

## Limits we know of

- No Snapdragon graphics were part of any test, neither through Vulkan nor through OpenCL.
- The launcher in the Vulkan and OpenCL packages was not started on a build machine.
- OpenCL cannot compute the weight format of some models on the graphics. Then the processor does the work,
  and aidevgen says so.
- No speed figure is published for these PCs. Measure yours with `.\aidevgen --benchmark`. What we measured on
  our own PC is under [Measured speed](../../README.md#highlights).

## Tell us what happened

Open the [issue forms](https://github.com/aiddevgen-dev/aidevgen-engine/issues/new/choose) and choose
"I tried a preview build". Please tell us:

- your PC, its processor, graphics and RAM
- the Windows version
- the file you downloaded
- whether it started
- whether the graphics were used, or the processor did the work
- the file `aidevgen-log.txt`, saved next to the launcher. It can show folder names of your PC, so remove
  what you do not want to share.

If a message about a missing file appears, send us its exact text. A report is welcome also when it simply
works. Every report moves a build from "preview" to "tested".

Want this set up on your own hardware, or built into your product? aidevgen builds private AI and on-premise AI deployments: [get in touch](https://aidevgen.org/getintouch/).
