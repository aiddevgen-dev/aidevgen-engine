# Run a local LLM on an AMD Radeon card: Vulkan or ROCm

This page is for owners of an AMD Radeon card. The aidevgen engine is a free local LLM engine built on
llama.cpp. It can use your card in two ways: through Vulkan in the normal downloads, or through ROCm in a
preview package. **We have run neither way on an AMD card.** Of the normal downloads we have run the Windows
x64 one on one PC with an NVIDIA card (Windows 10, Ryzen 9 5900X, RTX 3060 12 GB, 64 GB RAM), and the Linux
x64 one on the processor only, in an Ubuntu 22.04 container. The two ROCm packages were compiled by an
automatic build. On a build machine they were started on the processor only, with a tiny model and the
launcher. They have not yet been run on a real device, so you may be the first. If you own such a card,
please try it and tell us what happened, also when it simply works.

## What to download

| File | What it is for |
|---|---|
| `aidevgen-windows-x64.zip` | Windows 10/11, 64-bit: the card through Vulkan |
| `aidevgen-linux-x64.tar.gz` | Linux, 64-bit: the card through Vulkan |
| `aidevgen-1.2.7-windows-x64-rocm-PREVIEW.zip` | Windows x64: the card through ROCm (preview) |
| `aidevgen-1.2.7-linux-x64-rocm-PREVIEW.tar.gz` | Linux x64: the card through ROCm (preview) |

The first two are on the [newest release](https://github.com/aiddevgen-dev/aidevgen-engine/releases/latest)
page, the ROCm ones on the
[v1.2.7 release page](https://github.com/aiddevgen-dev/aidevgen-engine/releases/tag/v1.2.7).
Vulkan needs no extra kit, so it is the easier one to try first.

## Before you start

For both ways you need at least 40 GB of free disk space. The launcher downloads the model on the first start.

**Vulkan, with the normal download**

- Windows: the normal graphics driver. It already provides the Vulkan runtime that aidevgen needs.
- Linux: glibc 2.35 or newer (Ubuntu 22.04 or newer, or an equivalent distribution), the Vulkan loader and
  the Mesa Vulkan driver. On Ubuntu and Debian these are the packages `libvulkan1` and `mesa-vulkan-drivers`.

**ROCm, with a preview package**

- The card chip. Both ROCm packages were built for `gfx1100` chips (RX 7900 XTX / XT / GRE).
- AMD's ROCm run-time files of version 10.0.0. No file of AMD is in the packages. AMD gives its kit out free
  of charge.
- Windows: the AMD graphics driver. These ROCm files must be findable through PATH: `amdhip64_7.dll`,
  `amd_comgr.dll`, `rocm_kpack.dll`, and the rocblas and hipblas libraries. The file `NEEDS-ROCM.txt` in the
  package has the command that installs the kit. The folder that `rocm-sdk path --bin` prints holds these
  files.
- Linux: a system of the age of Ubuntu 24.04 or newer, and the OpenMP run-time library (`libgomp1` on Debian
  and Ubuntu). The file `ROCM-NEEDS.txt` in the package lists the libraries the card library asks for.

## Start it

**Vulkan.** Extract the normal download and start it. On Windows double-click `aidevgen.exe`. On Linux:

```
tar -xzf aidevgen-linux-x64.tar.gz
cd aidevgen
./aidevgen
```

**ROCm.** On Windows, right-click the zip, choose "Extract All", and open PowerShell in the folder. On Linux
the files are not inside a folder of their own, so make a new folder, move the file into it, and type
`tar -xzf aidevgen-1.2.7-linux-x64-rocm-PREVIEW.tar.gz` there. Then type these (on Windows write `.\aidevgen`
where this says `./aidevgen`):

```
./aidevgen --library rocm
./aidevgen --dothemath
./aidevgen --benchmark --library rocm
```

Without the launcher (on Windows the program is `llama-server.exe`):

```
./llama-server --list-devices
./llama-server -m <model file> --device ROCm0 -ngl 99
```

The preview packages also hold `README-UNTESTED.txt`. The name has stayed; please read it.

## What the launcher does with this card

**Through Vulkan.** With a card that has its own memory, aidevgen picks between the card and the processor by
itself. Graphics built into the processor share the memory and are an "untested card type": aidevgen does not
pick them by itself. Ask with `--library vulkan`, or with `--where gpu` on a PC with no other usable card.
Where no NVIDIA card does the work, aidevgen takes the profile `balanced` by itself. `--profile exact` gives
the model's own answers.

**Through ROCm.** The card is listed as an "untested card type". It gets no speed estimate, and aidevgen does
not pick it by itself.

- `--library rocm` takes only the cards used through ROCm.
- `--where gpu` also uses such a card, but only when the PC has no other usable card (no NVIDIA card and no
  Vulkan card with its own memory).
- The Windows ROCm package also has Vulkan in it: it is the normal Windows engine and launcher, without the
  NVIDIA files, plus the ROCm library. Type `--library rocm` so that the card is used through ROCm.
- If the start on the card fails, aidevgen goes on with the processor.
- After `--benchmark` has measured the setup, aidevgen shows that speed and can pick the setup by itself.
- The chat memory stays at 16 bit unless you type `--chat-bits`.
- More in the [usage guide](../usage.md#other-card-types-v127).

## Limits we know of

- No AMD card was part of any of our tests, not through Vulkan and not through ROCm.
- The ROCm packages were built for `gfx1100` chips only.
- No speed figure is published for any AMD card. Measure yours with `aidevgen --benchmark`. What we measured
  on our own PC is under [Measured speed](../../README.md#highlights).
- Through Vulkan, a card that is not NVIDIA gets 4 bit chat memory from v1.2.6. This was tested on one NVIDIA
  card driven through Vulkan, not on an AMD card. `--chat-bits 16` brings the old behaviour back.

## Tell us what happened

Open the [issue forms](https://github.com/aiddevgen-dev/aidevgen-engine/issues/new/choose). For a ROCm package
choose "I tried a preview build". For the normal download choose "It runs on my PC" or "Something does not
start or is wrong". Tell us your card, processor and RAM, your system and its version, the file you
downloaded, whether it started, and whether the card was used. Add the file `aidevgen-log.txt`, saved next to
the launcher. It can show folder names of your PC, so remove what you do not want to share. A report is
welcome also when it simply works. Every report moves a build from "preview" to "tested".

Want this set up on your own hardware, or built into your product? aidevgen builds private AI and on-premise AI deployments: [get in touch](https://aidevgen.org/getintouch/).
