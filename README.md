![aidevgen](docs/assets/aidevgen-banner.png)

# aidevgen engine: run Qwen4-35B-A3B on your own PC

[![Latest release](https://img.shields.io/github/v/release/aiddevgen-dev/aidevgen-engine?label=latest%20release&color=f5c400)](https://github.com/aiddevgen-dev/aidevgen-engine/releases/latest)
[![Downloads](https://img.shields.io/github/downloads/aiddevgen-dev/aidevgen-engine/total?label=downloads&color=257de0)](#downloads-over-time)
[![License: free, commercial use allowed](https://img.shields.io/badge/license-free%2C%20commercial%20use%20allowed-2ea44f)](#license)
[![Models on Hugging Face](https://img.shields.io/badge/models-on%20Hugging%20Face-ffcc4d)](https://huggingface.co/aidevgen)

**Run Qwen4-35B-A3B locally, with or without a graphics card.** aidevgen engine is a free local LLM engine
built on [llama.cpp](https://github.com/ggml-org/llama.cpp): fast, verified local LLM inference on consumer
CPUs and GPUs, with prebuilt Windows and Linux binaries and ready-made GGUF models.

- **One download for Windows or Linux.** Extract it and start it. There is nothing else to install.
- **A launcher that picks the setup for your PC:** the processor alone, an NVIDIA card (CUDA), or an AMD or
  Intel card (Vulkan). You can also choose everything yourself.
- **Ready-made GGUF models** of Qwen4-35B-A3B, a 35B-parameter mixture-of-experts model with about 3B active
  parameters. The launcher fetches the model on the first start.
- **A chat page in your browser, and an OpenAI-compatible server** (`llama-server`) for your own programs.
- **It runs on your machine.** Your chats stay on your PC.

**[Download v1.2.7](https://github.com/aiddevgen-dev/aidevgen-engine/releases/latest)** ·
[Install](#quick-start) · [Pick your system](#pick-your-system) · [Models](#models) ·
[Questions and answers](#questions-and-answers) · [Usage guide](docs/usage.md)

Built by [aidevgen](https://aidevgen.org), a [local AI development company](https://aidevgen.org/local-ai/) that delivers [private AI](https://aidevgen.org/private-ai/) and [on-premise AI](https://aidevgen.org/on-premise-ai/) deployments: [self-hosted LLMs](https://aidevgen.org/self-hosted-llm/) running on your own hardware, with nothing leaving your network.

**Use v1.2.7, the current release.** Every earlier release is superseded. [Versions](#versions) says what
each release added, and what to do if you have an older one.

<a name="quick-start"></a>
## Quick start: install a local LLM on Windows or Linux

1. Download the file for your operating system from the
   [latest release](https://github.com/aiddevgen-dev/aidevgen-engine/releases/latest) page (see
   the table below if you're unsure which one, or if you're not on Windows or Linux).
2. Extract it anywhere — there's nothing else to install.
3. **Windows:** double-click `aidevgen.exe` in the extracted folder. **Linux:** open a terminal in
   the extracted folder and run `./aidevgen`.

That's it: aidevgen looks at your PC, picks the best setup and shows it; press Enter to start it
(v1.2.4). It downloads the Qwen4-35B-A3B model for that setup once (later launches reuse the saved
copy) and opens the chat in your browser automatically, at `http://127.0.0.1:8080` (or the next free
port up to 8089). Keep the window open while you chat; closing it stops the AI.

### Pick your system

| Your system | Download | How to start | What it uses | Run by us |
|---|---|---|---|---|
| Windows 10/11, 64-bit, NVIDIA graphics card (GTX 10-series to RTX 50-series) | `aidevgen-windows-x64.zip` | Double-click `aidevgen.exe` | The card (CUDA) or the processor; aidevgen picks | Only Windows 10 with an RTX 3060 |
| Windows 10/11, 64-bit, AMD or Intel graphics card | `aidevgen-windows-x64.zip` | Double-click `aidevgen.exe` | The card (Vulkan) or the processor; aidevgen picks | No |
| Windows 10/11, 64-bit, no graphics card | `aidevgen-windows-x64.zip` | Double-click `aidevgen.exe` | The processor | Windows 10 only (processor only) |
| Linux, 64-bit (glibc 2.35+: Ubuntu 22.04+ or an equivalent distribution), NVIDIA graphics card | `aidevgen-linux-x64.tar.gz` | Terminal: `./aidevgen` | The card (CUDA) or the processor; aidevgen picks | No |
| Linux, 64-bit, AMD or Intel graphics card | `aidevgen-linux-x64.tar.gz` | Terminal: `./aidevgen` | The card (Vulkan) or the processor; aidevgen picks | No |
| Linux, 64-bit, no graphics card | `aidevgen-linux-x64.tar.gz` | Terminal: `./aidevgen` | The processor | Yes, in an Ubuntu 22.04 container |
| Windows on ARM, Linux on ARM | A `PREVIEW` package: see [Preview builds for other systems](#preview-builds-for-other-systems) | As the text files in the package say | The processor, or a card with the package made for it; a card of another library or built-in graphics only when you ask (untested) | No |
| macOS (Apple Silicon or Intel) | A `PREVIEW` package: see [Preview builds for other systems](#preview-builds-for-other-systems) | Terminal: `./aidevgen` | The processor; on Apple Silicon the Apple chip's graphics only when you ask (untested) | No |
| Older Linux (glibc older than 2.35, e.g. Ubuntu 20.04) | The download won't start | Build from source | — | No |
| Windows Subsystem for Linux (WSL2) | Untested | Use the Windows download above instead | — | No |
| Servers / no desktop (headless) | Same download as above | Advanced `llama-server` commands — see [docs/usage.md](docs/usage.md) | Whichever model you configure | Only Linux processor only, in a container |

**Guides for your hardware:**
[no graphics card](docs/guides/run-local-llm-without-gpu.md) ·
[Windows, step by step](docs/guides/install-local-llm-on-windows.md) ·
[NVIDIA cards](docs/guides/local-llm-on-nvidia-rtx.md) ·
[AMD Radeon](docs/platforms/amd-radeon-rocm-vulkan.md) ·
[Intel Arc and built-in graphics](docs/platforms/intel-arc-sycl-openvino.md) ·
[Mac](docs/platforms/local-llm-on-mac-apple-silicon.md) ·
[Windows on ARM](docs/platforms/snapdragon-windows-arm64.md) ·
[Linux on ARM](docs/platforms/linux-arm64.md) ·
[Android](docs/platforms/android-termux.md) ·
[RISC-V, IBM Z, POWER, LoongArch](docs/platforms/riscv-s390x-ppc64le-loongarch.md) ·
[iPhone and iPad library](docs/platforms/ios-xcframework.md)

**Guides for what you want to do:**
[hardware requirements](docs/guides/local-llm-hardware-requirements.md) ·
[which model fits your PC](docs/guides/best-local-llm-for-your-pc.md) ·
[an OpenAI-compatible server for your own programs](docs/guides/openai-compatible-local-server.md) ·
[a home server or a machine without a desktop](docs/guides/self-hosted-llm-server.md)

### Windows

1. Right-click the downloaded zip and choose "Extract All".
2. Open the extracted folder and double-click `aidevgen.exe`.
3. The first time, Windows will likely show a blue "Windows protected your PC" screen — that's
   normal for a new, unsigned program, not a sign anything is wrong. Click "More info", then
   "Run anyway". On some Windows 11 PCs, a stricter setting called Smart App Control may block it
   completely instead, with no "Run anyway" option — see `README-FIRST.txt`, included in the
   download, for what that means.
4. NVIDIA GPU: make sure the normal NVIDIA graphics driver is installed. AMD or Intel GPU: make
   sure the normal graphics driver is installed — on Windows it already provides the Vulkan
   runtime aidevgen needs.

### Linux

1. Extract the archive: `tar -xzf aidevgen-linux-x64.tar.gz` creates an `aidevgen` folder (a file
   manager's Extract works too — it also creates that folder).
2. `cd aidevgen`, then run `./aidevgen` — or, from a file manager, open that folder, right-click
   an empty area, choose "Open in Terminal", then run `./aidevgen`. Double-clicking may also work
   on some desktops (it opens its own terminal), but not every desktop supports this, so the
   terminal steps above are the reliable way to start it.
3. NVIDIA GPU: install the normal NVIDIA graphics driver — on Linux, that means NVIDIA's
   proprietary driver. AMD or Intel GPU: install the Vulkan loader and the Mesa Vulkan driver — on
   Ubuntu/Debian, the packages are `libvulkan1` and `mesa-vulkan-drivers`.

### Other systems

Windows on ARM, Linux on ARM, macOS (Apple Silicon or Intel), Android and some other systems have
no tested download yet. For them there are preview packages, listed in the next section: try the one
for your device and tell us how it went. Linux older
than glibc 2.35 (e.g. Ubuntu 20.04, where the prebuilt download won't start) has no download —
build from source instead. [docs/build-portable.md](docs/build-portable.md) has the exact options behind
the release builds; for just your own machine, a plain `cmake -B build -DGGML_NATIVE=ON` is
fastest. None of this is tested by this project on those systems. Windows Subsystem for Linux
(WSL2) is also untested — Windows users should use the Windows download above instead.

<a name="untested-builds-for-other-systems"></a>
### Preview builds for other systems

For the systems below there are packages on the [v1.2.7 release page](https://github.com/aiddevgen-dev/aidevgen-engine/releases/tag/v1.2.7) with `PREVIEW` in their names. They were compiled from the v1.2.7 source by an automatic build. **We do not own these devices, so none of the packages has been run on a real device of its kind yet, and no graphics card was part of any build machine: you may be the first.** If you own such a device, please try the package for it and [open an issue](https://github.com/aiddevgen-dev/aidevgen-engine/issues) to say what happened, also when it simply works. Every report moves a build from "preview" to "tested".

Every package holds the engine and the launcher together; the iPhone file is a library. Until 2026-12-30 these files had `UNTESTED` in their names. They are the same files (content and check sums are unchanged), and the text file inside each is still called `README-UNTESTED.txt`.

| File | For | Started on a build machine | Run on a real device |
|---|---|---|---|
| `aidevgen-1.2.7-linux-arm64-PREVIEW.tar.gz` | Linux on an ARM processor | yes: tiny model and launcher, on an ARM machine | not yet |
| `aidevgen-1.2.7-windows-arm64-PREVIEW.zip` | Windows on ARM (Snapdragon X class) | yes: tiny model and launcher, on an ARM machine | not yet |
| `aidevgen-1.2.7-macos-arm64-PREVIEW.tar.gz` | Mac with an Apple processor (M1 and later), macOS 13.3 or newer | yes: tiny model and launcher, on an M1 build machine | not yet |
| `aidevgen-1.2.7-macos-x64-PREVIEW.tar.gz` | Mac with an Intel processor, processor only | yes: tiny model and launcher | not yet |
| `aidevgen-1.2.7-linux-x64-rocm-PREVIEW.tar.gz` | Linux x64 with an AMD card through ROCm; needs AMD's ROCm kit | on the processor only: tiny model and launcher | not yet |
| `aidevgen-1.2.7-windows-x64-rocm-PREVIEW.zip` | Windows x64 with an AMD card through ROCm (built for gfx1100 chips); needs AMD's ROCm kit | on the processor only: tiny model and launcher | not yet |
| `aidevgen-1.2.7-linux-x64-sycl-PREVIEW.tar.gz` | Linux x64 with an Intel card through SYCL; needs Intel's oneAPI run-time | on the processor only: tiny model | not yet |
| `aidevgen-1.2.7-windows-x64-sycl-PREVIEW.zip` | Windows x64 with an Intel card through SYCL; needs Intel's oneAPI run-time | on the processor only: tiny model and launcher | not yet |
| `aidevgen-1.2.7-linux-x64-openvino-PREVIEW.tar.gz` | Linux x64 with OpenVINO; needs Intel's OpenVINO run-time | on the processor only: tiny model | not yet |
| `aidevgen-1.2.7-windows-x64-openvino-PREVIEW.zip` | Windows x64 with OpenVINO; needs Intel's OpenVINO run-time | on the processor only: tiny model and launcher | not yet |
| `aidevgen-1.2.7-linux-arm64-cuda-PREVIEW.tar.gz` | Linux on ARM with an NVIDIA card (CUDA 13) | on the processor only: tiny model | not yet |
| `aidevgen-1.2.7-linux-arm64-vulkan-PREVIEW.tar.gz` | Linux on ARM with a Vulkan card | on the processor only: tiny model | not yet |
| `aidevgen-1.2.7-windows-arm64-vulkan-PREVIEW.zip` | Windows on ARM with a Vulkan card | on the processor only: tiny model, on an ARM machine | not yet |
| `aidevgen-1.2.7-android-arm64-PREVIEW.tar.gz` | Android (ARM64), for a terminal app such as Termux | no | not yet |
| `aidevgen-1.2.7-android-arm64-opencl-PREVIEW.tar.gz` | Android (ARM64) with OpenCL for Adreno graphics | no | not yet |
| `aidevgen-1.2.7-linux-arm64-opencl-PREVIEW.tar.gz` | Linux on ARM with OpenCL for Adreno graphics | no | not yet |
| `aidevgen-1.2.7-windows-arm64-opencl-PREVIEW.zip` | Windows on ARM with OpenCL for Adreno graphics | no | not yet |
| `aidevgen-1.2.7-linux-s390x-PREVIEW.tar.gz` | Linux on IBM Z (s390x) | no | not yet |
| `aidevgen-1.2.7-linux-ppc64le-PREVIEW.tar.gz` | Linux on POWER (ppc64le) | the engine only, under an emulator | not yet |
| `aidevgen-1.2.7-linux-riscv64-PREVIEW.tar.gz` | Linux on RISC-V (riscv64) | the engine only, under an emulator | not yet |
| `aidevgen-1.2.7-linux-loongarch64-PREVIEW.tar.gz` | Linux on LoongArch | no | not yet |
| `aidevgen-1.2.7-ios-xcframework-LIBRARY-ONLY-PREVIEW.zip` | iPhone and iPad: a library for app developers, no launcher | no | not yet |

- By itself the launcher (`aidevgen`) of version 1.2.7 picks NVIDIA (CUDA) cards, Vulkan cards with their own memory, and the processor. In the AMD ROCm, Intel SYCL, OpenVINO, OpenCL and Metal (Mac with an Apple processor) packages the card is listed as an "untested card type" and used when you ask: `aidevgen --library NAME`, or `aidevgen --where gpu` on a PC with no other usable card (not for OpenVINO). Built-in graphics that share the memory are treated the same way. `llama-server` can also be started by hand. The text files in each package say what must be installed first.
- The AMD ROCm, Intel SYCL and OpenVINO packages hold no file of AMD or Intel. The maker's own kit, which AMD and Intel give out free of charge, has to be installed; a text file in the package says which one.
- `linux-arm64-cuda` holds three run-time files of the NVIDIA CUDA Toolkit. They stay under NVIDIA's licence terms; the notice is in the package (`licenses/NOTICE-NVIDIA-CUDA.txt`).
- On a Mac the programs are not signed. By itself the launcher plans for the processor there.
- The launcher's code for Mac and Android is part of the source from version 1.2.7 on. It is new and has not run on a real device.
- `linux-s390x`, `linux-riscv64`, `linux-loongarch64` cannot download a model (no HTTPS in them): put the model file on the machine yourself and start `llama-server -m <model file>`.
- The Linux packages were made on Ubuntu 24.04 and need a system of that age or newer.
- The recipe that makes these files: https://github.com/aiddevgen-dev/aidevgen-engine-builds

<a name="what-you-need"></a>
### What you need: local LLM hardware requirements

A model does not have to fit in memory completely. It stays on the drive, and each word needs only a
small part of it. Memory size decides how fast it runs, not whether it runs.

aidevgen picks the model and the setup for your PC. `aidevgen --dothemath` (v1.2.4) shows every choice
for your PC, with how fast each is expected to be (an estimate); add `--details` to see why. From v1.2.5
it also shows the longest chat of each choice, and uses the speed your PC measured itself with
`--benchmark` (from v1.2.6 also the one measured when a setup first starts). The launcher gives one of four answers for a setup:

- **full speed**
- **slower:** part of the model is read from the drive
- **very slow**
- **cannot run**

The only thing that stops a start is no room on the drive for the download. No speed is promised for
PCs with little memory.

aidevgen does not pick graphics built into the processor (integrated graphics) by itself: on a PC
with only those, it runs on the CPU. From v1.2.7 you can ask for them, as an untested card type, and
after `--benchmark` has measured such a setup aidevgen can pick it by itself (see
[Other card types](#other-card-types-v127)).

The model downloads once (about 34 GB for Mango, 31 GB for Cherry, 27 GB for Durian, 21 GB for Kiwi
or 17 GB for Ternberry), then every later launch reuses the saved copy.

Make sure you have at least 40 GB of free disk space before the first run, whichever model
aidevgen picks. If a setup does not start, aidevgen tries the next lower one by itself and says so.
If that one uses another model, it is a separate download, so keep room for a second one.

From v1.2.6 finished chats are also kept on the drive the model is on, so they take room there
too. `--chat-store-size` sets how much, and `--chat-store off` keeps none.

**[docs/usage.md](docs/usage.md)** has the full guide: the easiest path step by step, the advanced
`llama-server` commands for running it yourself, the API, and what each error message means.

## Models

GGUF weights on [huggingface.co/aidevgen](https://huggingface.co/aidevgen), all Qwen4-35B-A3B:

| Model | Use it for | Size |
|---|---|---|
| [**Mango**](https://huggingface.co/aidevgen/Mango-Qwen4-35B-A3B-GGUF) | CPU inference (recommended) | ~34 GB |
| [**Cherry**](https://huggingface.co/aidevgen/Cherry-Qwen4-35B-A3B-GPU-GGUF) | GPU max speed (recommended) | ~31 GB |
| [**Durian**](https://huggingface.co/aidevgen/Durian-Qwen4-35B-A3B-Uncensored-GGUF) | Uncensored CPU inference | ~27 GB |
| [**Kiwi**](https://huggingface.co/aidevgen/Kiwi-Qwen4-35B-A3B-1bit-GGUF) | Low-RAM machines (experimental, lower quality) | ~21 GB |
| [**Ternberry**](https://huggingface.co/aidevgen/Ternberry-Qwen4-35B-A3B-Ternary-GGUF) | Smallest download (ternary, lower quality) | ~17 GB |

Five more research variants (Lemon, Lime, Yuzu, Pomelo, Citron) are kept for transparency; each
card says what it tested and why it wasn't chosen.

## Questions and answers

### Can I run Qwen4-35B-A3B without a graphics card?

Yes. aidevgen runs on the processor alone, and on a PC with no usable graphics card it picks that by itself.
Mango is the model recommended for it (see [Models](#models)). [Measured speed](#highlights) has what we
measured on our own processor. No speed is promised for other hardware, so measure yours with
`aidevgen --benchmark`.

### How much RAM do I need to run it?

A model does not have to fit in memory completely. It stays on the drive, and each word needs only a small
part of it. Memory size decides how fast it runs, not whether it runs. `aidevgen --dothemath` shows every
choice for your PC, with how fast each is expected to be (an estimate). The drive needs at least 40 GB free
before the first run. See [What you need](#what-you-need).

### Which model should I pick?

You do not have to pick one: aidevgen picks the model and the setup for your PC. To choose yourself: Mango for
the processor, Cherry for a graphics card, Durian for uncensored answers, Kiwi for PCs with little RAM
(experimental, lower quality), Ternberry for the smallest download (lower quality). `aidevgen --model NAME`
starts one at once. See [Models](#models).

### Does it work with AMD or Intel graphics cards?

The Windows and Linux downloads use an AMD or Intel card through Vulkan, and aidevgen picks between the card
and the processor. So far we have run Vulkan only on our NVIDIA card, not on an AMD or Intel card: if you
have one, please [tell us](https://github.com/aiddevgen-dev/aidevgen-engine/issues/new/choose) how it goes.
For AMD ROCm, Intel SYCL and Intel OpenVINO there are preview packages: see
[Preview builds for other systems](#preview-builds-for-other-systems).

### Does it run on a Mac?

There are preview packages for Macs with an Apple processor (M1 and later, macOS 13.3 or newer) and for Macs
with an Intel processor. Both started on a build machine with a tiny model. Neither has been run on a real Mac
yet, so you may be the first. The programs are not signed. By itself the launcher plans for the processor on a
Mac; on an Apple processor it uses the chip's graphics when you ask (`aidevgen --library metal`). See
[Preview builds for other systems](#preview-builds-for-other-systems).

### Does it change the model's answers?

With `--profile exact`, no: that is the model's own output, unchanged. Every other profile gives up a little
of that for speed, and says so: `exact_fast` can differ in wording, `high` and `balanced` have a small
measured quality cost, and the faster profiles go further. Where an NVIDIA card does not do the work, aidevgen
takes `balanced` by itself; `--profile exact` always brings the model's own answers back. For each single
speed-up, the tables under [What's different from llama.cpp](#whats-different-from-llamacpp) say whether it
can change the output.

### Can my own program use it? Is the server OpenAI-compatible?

Yes. `llama-server` serves an OpenAI-compatible API on `http://127.0.0.1:8080` (or the next free port), so
OpenAI-compatible clients and SDKs can talk to it. A program can also start `aidevgen` itself and read what it
does. See [Using it in your product](#using-it-in-your-product).

### Does it send my data anywhere?

No. The download makes no network calls you didn't ask for: it talks to Hugging Face to fetch the model the
first time, and to your own browser to show the chat page. Your chats stay on your PC. See
[Is this safe to run?](#is-this-safe-to-run)

### How do I update to a new version?

Download the newest release and extract it to a new folder. The models are not in that folder: they are in the
standard Hugging Face cache on your drive, so the new version finds them there. `llama-server --version` shows
which version you have.

### Something does not work. Where do I look?

`aidevgen-log.txt`, saved next to the launcher, says what aidevgen picked.
[If something goes wrong](docs/usage.md#4-if-something-goes-wrong) lists the messages and what to do. If that
does not solve it, [open an issue](https://github.com/aiddevgen-dev/aidevgen-engine/issues/new/choose): a
short form asks for what we need to help you.

## Choose for yourself (needs v1.2.4)

You do not have to choose anything. If you want to, open a terminal in the extracted folder:

```
aidevgen                    picks the best setup for this PC and shows it. Enter starts it.
aidevgen --dothemath        shows every choice for this PC, with its speed.
aidevgen --model kiwi       starts Kiwi at once, no questions.

You can choose four things (leave any out and aidevgen picks it):
  1. Model:        --model NAME     mango, cherry, kiwi, durian, ternberry
  2. Where:        --where PLACE    cpu, gpu, hybrid
  3. Profile:      --profile NAME   exact, exact_fast, high, balanced, fast, faster, turbo, turbo_plus
  4. Chat length:  --context SIZE   8k, 16k, 32k, 64k, 128k ... 1m, auto
  Chats:           --chats N        or auto
  Chat memory:     --chat-bits N    4, 8, 16
  Stored chats:    --chat-store FOLDER or off, --chat-store-size SIZE

Examples:
  aidevgen --model kiwi
  aidevgen --model durian --where cpu --profile balanced
  aidevgen --model kiwi --where cpu --profile balanced --context 64k

Help on one option:   aidevgen --help model
More options:         --threads N  --benchmark  --library NAME  --help
For apps:             --json  --no-browser  --port N  --self-measure
Older options:        --exact  --force <plan>  --redetect
```

In Windows PowerShell write `.\aidevgen`, and on Linux `./aidevgen`, where this says `aidevgen`.

- **Where:** `--where cpu`: processor only, the model is read into RAM. `--where hybrid`: the graphics
  card computes, with RAM behind it. `--where gpu`: everything a word needs is on the graphics card.
- **Profile: more speed with one word.** For every word it writes, the model picks 8 experts (parts of
  itself) and adds up their work. Most of the result comes from the few it rates highest. A profile says
  how many of the 8 are used: fewer experts, less work, more speed.
  - `exact` (8 of 8): the model's own output, unchanged.
  - `exact_fast` (8 of 8): exact's settings with the speed-ups and the small chat memory. Replies can
    differ in wording (`--chat-bits 16` brings them closer to `exact`).
  - `high` (6) and **`balanced` (5): the everyday choice.** Faster, with a small measured quality cost.
    aidevgen takes `balanced` by itself wherever an NVIDIA card does not do the work.
  - `fast` (4) and `faster` (3): more speed with every step, for chat, drafts and brainstorming. `fast` has
    part of its accuracy test behind it. `faster` passed our short test; its full accuracy test is still
    to come.
  - `turbo` and `turbo_plus` (2): the most speed. Experimental.

  Start with `balanced`. While the answers stay good for your work, go one step faster. `--profile exact`
  always brings the model's own answers back. Then [tell us](https://github.com/aiddevgen-dev/aidevgen-engine/issues) which profile you use and for what.
  [Pick a profile](docs/usage.md#pick-a-profile) has the table and the measured numbers. From v1.2.6,
  where the processor does the work, `fast`, `faster`, `turbo` and `turbo_plus` read 256 in place of 512
  blocks of a long chat: about 0.01 higher loss in our test, no fact lost.
- **Chat length:** `--context 8k` is the usual size and holds about 6,100 words of one chat. Longer
  chats (`16k`, `32k`, `64k`, `128k`, or a number of tokens) take more memory. From v1.2.5 the list goes
  up to `1m`, and `--context auto` takes the longest chat that fits your PC at full speed. When a chat is
  nearly full, and again when it is full, aidevgen says so in its window.
- **Chat memory (v1.2.5):** `--chat-bits 4`, `8` or `16` says how precisely the chat so far is kept. Left
  out, it is 4, and 16 with `exact`. With less precision a longer chat fits in the same memory, and replies
  can differ in wording. From v1.2.6 a card that is not NVIDIA gets the same default (before, it kept 16);
  that was tested on one NVIDIA card driven through Vulkan, not on an AMD or Intel card. A card used through
  AMD ROCm, Intel SYCL, Apple Metal, OpenCL or OpenVINO (v1.2.7, untested) keeps 16 unless you type a value.
- **Card library (v1.2.7):** `--library NAME` takes only the cards of one card library, for example
  `--library rocm`. See [Other card types](#other-card-types-v127).
- **Long chats (v1.2.6):** with every profile except `exact`, a long chat (`--context` above 16k) that your PC
  cannot hold in full where the model runs goes on by forgetting its oldest part.
- **Chats (v1.2.6):** `--chats auto` takes a second place when your PC has the memory for it. Without
  `--chats` there is one place.
- **Stored chats (v1.2.6):** finished chats are kept in a folder `chats` in that model's folder of the Hugging
  Face cache. `--chat-store FOLDER` names another folder, `--chat-store off` keeps none,
  `--chat-store-size 20g` sets the limit.
- **Help:** `aidevgen --help model` explains one option. The other pages are `where`, `profile`,
  `context`, `chat-bits` (v1.2.5), `chats`, `threads`, `benchmark`, `dothemath` and `json`. From v1.2.6 the help
  also covers the new options, and from v1.2.7 `library`.

The [usage guide](docs/usage.md#choosing-it-yourself-which-model-where-it-runs-which-profile-how-long-a-chat-needs-v124)
says more about each, and how another program can use aidevgen.

<a name="highlights"></a>
## Measured speed

These numbers are measured, not estimated, and are specific to the hardware listed; each was
checked against the raw benchmark data behind it. **No numbers are published for any other
hardware** — if your CPU or GPU isn't listed, treat these as directional,
not a guarantee.

### v1.2.3: faster on graphics cards

Measured on one Windows PC (Ryzen 9 5900X, RTX 3060 12 GB, 64 GB RAM):

| Setup | v1.2.2 | v1.2.3 | Processor cores used |
|---|---|---|---|
| NVIDIA card: launcher's settings plus the optional drafter file, Mango model | 66 tok/s | **84 tok/s** | 7 to 1 |
| Vulkan on the same card, Mango model | 39 tok/s | **44 tok/s** | about the same |
| Ternberry on the NVIDIA card, hand-set flags | 60 tok/s | **69 tok/s** | 7 to 1.5 |
| Processor only | 26.5 tok/s | 26.8 tok/s | about the same |

The [release notes of each release](https://github.com/aiddevgen-dev/aidevgen-engine/releases) list its
fixes and known limitations.

### v1.2.1: `--dld-profile` + `--mtp-override`, all 4 models, Ryzen 9 5900X / RTX 3060 12 GB

Decode speed gain from `--dld-profile balanced --mtp-override` vs. plain, 8-prompt chat/code/math/
prose mix, quiet machine. Durian: 2 alternating cycles. Mango/Cherry/Kiwi: one clean pass each, not
yet alternating-cycle-confirmed the way Durian's number is (see each model's own card):

| Model | CPU | GPU |
|---|---|---|
| Mango | **+32.7%** | **+30.9%** |
| Kiwi | **+23.3%** | **+27.3%** |
| Cherry | **+22.5%** | **+20.5%** |
| Durian | **+9.4%** (`--mtp-override` alone — see its own card for the profile breakdown) | **+9.1%** alone, **+19.3%** with `--dld-profile balanced` |

See each model's own card for the full per-profile table (quality cost, and how far each profile has
been checked) and the exact commands.

### Previous rounds

| Area | Result | Hardware |
|---|---|---|
| CPU decode speed, production config | **+13.86%** (19.26 → 21.92 tok/s) | Ryzen 9 5900X |
| CPU decode, 16 GB RAM cap | **3.874 → 8.363 tok/s** (2.16x) via the RAM-tier work | Ryzen 9 5900X, RAM capped to 16 GB via a Windows Job Object |
| GPU correctness + speed fix | **+21.19%** on the isolated diagnostic config (43.28 → 52.45 tok/s) | RTX 3060 12 GB |
| GPU production profile (`max-speed`) | ~64.8–68.1 tok/s | RTX 3060 12 GB — reported as **not a confirmed gain**: the range overlaps the ~66.3 tok/s measured before these changes, so the diagnostic-config gain above is not shown at full-profile level |

Every number above comes from alternating A/B measurement cycles, and every change that touches
the math was compared with the unchanged path before it was counted.

## Get the highest tok/s

aidevgen's launcher already applies the fastest settings this project has verified: on CPU it
runs the full `AIDEV_*` speed stack from the tables under [What's different from llama.cpp](#whats-different-from-llamacpp) plus MTP speculative decoding, and on a
GPU it runs the "max-speed" profile (the model's layers on the GPU, the routed experts in system
RAM with the most-used ones cached on the GPU, flash attention, MTP + n-gram speculative
decoding). For most people, just using the launcher
**is** the fastest setup. A few things are still up to you:

- **Use an NVIDIA graphics card if you have one.** The reference machine measured below (an RTX 3060
  12 GB) was roughly 3x faster on its card than on its processor. Smaller cards have not been tested
  on real hardware.
- **Before starting, close programs that use the graphics card** — games, video players/editors,
  screen recorders, overlays, browser tabs playing video. The GPU's expert cache is sized from
  free video memory at the moment aidevgen starts, and those programs also compete for its time.
  Close other big memory users too.
- **Laptops:** plug in the charger and set the best-performance power mode (Windows: Settings →
  System → Power → Power mode → Best performance).
- **CPU-only:** speed is mostly limited by memory bandwidth. RAM installed as a matched pair or
  set (dual channel or more) helps; avoid running other heavy programs at the same time.
- **Keep the model cache on an SSD:** loading is faster. It also matters for tok/s when the model does
  not fit in memory completely, because part of it is then read from the drive. From v1.2.6 stored chats
  are written and loaded there too.
- **Run one copy at a time.**
- **If it seems slow, check `aidevgen-log.txt`**, saved next to the launcher — it names the
  backend it picked (CUDA / Vulkan / CPU) and the CPU code path, so you can confirm it found your
  GPU. `--force cuda-cherry` and `--force vulkan-cherry` exist for testing a specific backend.

Earlier measurements with the Cherry model, from one machine only (Ryzen 9 5900X, 64 GB RAM,
RTX 3060 12 GB, Windows build, before v1.2.3; the v1.2.3 numbers are under [Measured speed](#highlights)):

- Cherry on the RTX 3060 (CUDA, max-speed profile): 59-68 tok/s
- Cherry on the same RTX 3060 through Vulkan: about 40 tok/s
- Mango on the Ryzen 9 5900X (CPU, production setup): about 22 tok/s

No other hardware has been measured, and the Linux build has no speed measurements yet — treat
other hardware as untested.

**Running `llama-server` yourself:** [docs/usage.md](docs/usage.md#2-the-fastest-way-to-run-llama-server-yourself)
has the exact, canonical commands behind the launcher — one per device, for every model. The short
version:

- Set `-t` to your processor's physical core count, not its thread count — on the 12-core
  reference CPU, `-t 8` was fastest.
- Always include the `--spec-type draft-mtp ...` speculative-decoding flags — most of the speed
  comes from them.
- On CPU, the `AIDEV_*` speed flags switch on by themselves for the Qwen4 models aidevgen ships
  (v1.2.2 and newer). Add `--dld-profile exact_fast` (needs v1.2.4): exact's settings with the speed-ups
  and, from v1.2.5, the small chat memory: replies can differ in wording. For replies closer to `exact`,
  add `-ctk f16 -ctv f16`.
- Pick the backend with `-dev none` (CPU), `-dev CUDA0` (NVIDIA), or `-dev Vulkan0` (AMD/Intel).
- On GPU, add `-cmoe --moe-cache-mib N --moe-cache-cpu-share 0`. On NVIDIA, `N` is your free video
  memory in MiB minus 4000, and the usage guide's NVIDIA command also uses `-t 1`.
- Keep `-ot per_layer_token_embd.weight=CPU -lm none --lazy-mode off -nr -np 1 -c 8192 --jinja`
  (plus `-ngl 99 -fa on -ub 1024` on GPU) exactly as shown — they're part of the measured setup.

<a name="versions"></a>
## Versions: which one to use, and what each added

**Use v1.2.7, the current release:** [download it here](https://github.com/aiddevgen-dev/aidevgen-engine/releases/latest).
v1.2.7 holds everything of v1.2.6 and v1.2.5, so v1.2.7 is the one to use, and every earlier release is superseded.
v1.2.7 lets the launcher use more graphics cards when you ask (see [Other card types](#other-card-types-v127)).
v1.2.6 is about how chats are handled (see [Chats](#chats-v126)). v1.2.5 keeps longer chats
in the same memory and adds `--chat-bits` and `--context auto`. The command line, the app mode and the chat API work
as in v1.2.4; these releases only add, with one change on some PCs in what `--where gpu` and `--where hybrid` do (see
[Other card types](#other-card-types-v127)). Replies of every profile except `exact` can differ in wording from v1.2.4: the
[release notes](https://github.com/aiddevgen-dev/aidevgen-engine/releases) of v1.2.5 and v1.2.6 list what changes by
itself. If you have v1.2.3prod or older, please upgrade (`llama-server --version` shows which you have). On v1.2.3
(without "prod"), the Kiwi and Durian models could download the small drafter file instead of the model; v1.2.3prod
and newer fix that. The [usage guide](docs/usage.md) is written for v1.2.7; what it marks "v1.2.7" does not exist on
v1.2.6 or earlier, what it marks "v1.2.6" does not exist on
v1.2.5 or earlier, what it marks "v1.2.5" does not exist on v1.2.4 or earlier, what it marks "v1.2.4" does not exist
on v1.2.3prod or earlier, and what it marks "v1.2.2" does not exist on v1.2.1 or earlier.

### Other card types (v1.2.7)

The launcher (`aidevgen`) can now use more graphics cards: cards used through AMD ROCm, Intel SYCL, Intel
OpenVINO, OpenCL (Snapdragon / Adreno graphics) and Apple Metal, and built-in graphics that share the memory
with the processor (through Vulkan, and Apple chips through Metal). **None of these has been run on a real
device: they are untested.** Which card libraries are there depends on your download. The two tested downloads
(Windows x64, Linux x64) hold NVIDIA (CUDA) and Vulkan, so there this matters for built-in graphics. The other
libraries are in the [preview builds for other systems](#preview-builds-for-other-systems).

- **Listed, not picked.** Such a card is listed and marked "untested card type". It gets no speed estimate, and
  aidevgen does not pick it by itself.
- **Used when you ask.** `aidevgen --library NAME` takes only the cards of one card library: `cuda`, `vulkan`,
  `rocm`, `sycl`, `metal`, `opencl` or `openvino`. `aidevgen --where gpu` also uses such a card when the PC has no
  other usable card (no NVIDIA card and no Vulkan card with its own memory). An OpenVINO card is used only with
  `--library openvino`. An NVIDIA card that aidevgen uses through CUDA is a `cuda` card only: `--library vulkan`
  leaves it out and takes only other cards, for example built-in graphics.
- **Not every model on every library.** Some card libraries (Metal, SYCL, OpenCL, OpenVINO) cannot compute the
  weight format of some models on the card. Then the processor does the work, and aidevgen says so.
- **Shared memory.** Where the graphics share the memory with the processor, aidevgen puts the whole model on the
  graphics or on the processor, never a part on each.
- **Measured on your PC.** `aidevgen --benchmark` with the same choices measures the setup. After that the
  measured speed is shown, and aidevgen can pick that setup by itself.
- **If the start on the card fails,** aidevgen goes on with the processor.

One thing behaves differently from v1.2.6: with `--where gpu` or `--where hybrid` on a PC whose only graphics are
built-in or belong to one of these libraries (OpenVINO excepted), v1.2.6 used the processor and said so. v1.2.7 uses that graphics
when the model can run there, and the processor otherwise or when that start fails. Without `--where` and
`--library`, and as long as you have not measured such a card, aidevgen picks what v1.2.6 picked.
`aidevgen --help library` says more, and so does the [usage guide](docs/usage.md#other-card-types-v127).

### Chats (v1.2.6)

Nothing of this needs a setting. The [usage guide](docs/usage.md#chats-v126) says more about each. No speed or
memory figures are published for these parts.

- **A reply nobody reads ends by itself.** Close the tab or the app in the middle of a reply, and the engine ends
  that reply after about 30 seconds, or at once when another request is waiting. A reply that is still being read
  goes on.
- **An app can ask before a reply is stopped.** When every chat place is busy with a reply that is being read, an
  app that asks for it is told at once, and can ask its user "stop that chat and start this one?".
- **A reply without guessed words, for apps.** With `"aidev_no_guess": true` in its request, an app gets that one
  reply without guessed words, for example to see what guessing gains on your PC.
- **Finished chats are kept on the drive.** `aidevgen` writes a chat to a folder `chats` in that model's folder
  as soon as its reply has ended, and loads it when you go on with it. `--chat-store off` switches that off.
- **A long chat goes on.** When you ask for a long chat (`--context` above 16k) that your PC cannot hold in
  full where the model runs, the oldest part after the start of the chat is forgotten and the chat goes on. A
  detail that stood only there can be gone. Never with `--profile exact`.
- **Two chats at once when there is room.** `--chats auto` takes a second chat place when your PC has the memory
  for it.
- **Your PC is measured by itself.** The first time a setup starts, a short speed check runs, and
  `--dothemath` uses it. You can skip it. The check also notes what a guessed word costs on your PC; nothing
  uses that to change a setup yet.

## What's different from llama.cpp

**aidevgen engine** is built on [llama.cpp](https://github.com/ggml-org/llama.cpp), tuned to run
**Qwen4-35B-A3B** — a 35B-parameter, ~3B-active-parameter mixture-of-experts model — fast on
consumer CPUs and GPUs, and to work well with other GGUF models generally. Every optimization in
aidevgen engine is gated behind its own `AIDEV_*` flag. A flag is off unless you set it or the tables
below say otherwise, and the speed flags switch on by themselves for the Qwen4 models aidevgen ships.
Where a change touches the math rather than just scheduling or memory, it is compared with the
unflagged path before it ships; the "Changes output?" column below says what to expect. This repo is
not affiliated with `ggml-org` or `ggml.ai`.

Every change here is an `AIDEV_*` environment variable. Setting a flag to `0` gives the upstream code
path for every flag below unless the table says otherwise. For the Qwen4 models aidevgen ships, the
engine switches the speed flags on by itself (since v1.2.2), so for those flags "off" in the Default
column applies to other models. "Changes output?" means
whether the flag can change the generated tokens, not just speed or memory.

### Production CPU flag stack

This is the specific combination measured in the "CPU decode speed, production config" result
above, on the dense Qwen4-35B-A3B GGUF:

| Flag | What it does | Default | Changes output? |
|---|---|---|---|
| `AIDEV_RANGEKERN` | AVX2 per-range quantized matmul kernel for Q4_K/Q5_K/Q6_K that mirrors the existing scalar `vec_dot` instruction-for-instruction | off | No |
| `AIDEV_HC_FAST` | Hoists the per-element index math in the hyper-connection combine ops to run once per contiguous run instead of once per element, with an AVX2 fast path and a fused sigmoid*scale variant | off | No |
| `AIDEV_FUSED_GATE` | Fuses the sigmoid-then-multiply output gate (Gated DeltaNet and QSA attention output) into a single graph node instead of two | off | No |
| `AIDEV_GDN_STATE_DIRECT` | Writes the Gated DeltaNet recurrent state straight into its cache cell instead of into a scratch tensor plus a separate copy node, only when that's provably safe for the node in question | off | No |
| `AIDEV_SKIP_EMPTY` | Skips dispatching the zero-element FILL/GET_ROWS/CPY ops that MTP replay's 0-row cache bookkeeping emits every step | off | No |
| `AIDEV_SMALLFOLDS` | Fuses a Gated DeltaNet RMS_NORM node and its trailing SCALE node into one fused op | off | No |
| `AIDEV_QSAHOIST` | Builds the QSA indexer's weight-scale/keep-mask constant tensor once per ubatch and reuses it across layers, instead of rebuilding it every layer | off | No |
| `AIDEV_MASK_SKIP` | Skips the dot-product work for attention spans a cheap prescan shows are fully masked out | off | No |
| `AIDEV_AUTO_TOPOLOGY` | Pins worker threads across the machine's real memory-link / last-level-cache / NUMA domains instead of a hardcoded mask. Placement only — never changes the thread *count* | off | No |
| `AIDEV_SPEC_GATE` (+ `AIDEV_SPEC_GATE_C`, `AIDEV_ADAPTIVE_PMIN`) | Confidence-gates which MTP/n-gram speculative drafts get offered to the target model at all | off | No on CPU (checked in the production test). **Not recommended on GPU:** there, a variant of this gate changed the output on 7 of 10 test prompts, and it was rejected for GPU use |

**New in v1.2.4: six switches that speed up processor-only use.** They are not part of the measured
result named above.

| Flag | What it does | Default | Changes output? |
|---|---|---|---|
| `AIDEV_DRAFT_STORE_ONLY` | Stops a drafting pass that has no outputs once it has stored its keys and values. Switches itself off when the drafting layer is on a graphics card | off (on for qwen4exp with a `--dld-profile` other than `exact`) | No |
| `AIDEV_SAMPLER_COPY_LAZY` | Copies the sampler state only when a checkpoint could need it, not on every drafting step | off (on for qwen4exp with a `--dld-profile` other than `exact`) | No |
| `AIDEV_PARTIAL_SORT` | Sorts only the experts that are used, not all of them | off (on for qwen4exp with a `--dld-profile` other than `exact`) | No |
| `AIDEV_QSA_SHARE_ALL` | Shares one block selection between the attention layers while the whole chat still fits (about 2,048 tokens) | off (on for qwen4exp with a `--dld-profile` other than `exact`) | No |
| `AIDEV_HEAD_TOP` | Keeps only the best scores of the output layer when the sampler needs no others. If a grammar refuses the chosen token, the full list of that position is computed | off (on for qwen4exp with a `--dld-profile` other than `exact`) | No, except that exact ties can be broken differently with a temperature above 0 |
| `AIDEV_HEAD_SCREEN` | Uses a 1-bit copy of the output layer (about 83 MB of RAM) to find the few rows that need to be read. Needs `AIDEV_HEAD_TOP` | off (on for qwen4exp with a `--dld-profile` other than `exact`) | No difference seen in 3,000 tokens, but not guaranteed |

**New in v1.2.5: three switches for long chats.** No speed gain is claimed for them.

| Flag | What it does | Default | Changes output? |
|---|---|---|---|
| `AIDEV_KV_LAZY` | Takes chat memory that is in RAM as the chat grows, not all of it at the start. If the PC runs out of memory while a chat grows, the engine stops with one plain line (on Linux the system ends the program instead, and `aidevgen` says so). Not on Mac | off (on for qwen4exp on Windows and, from v1.2.6, on Linux) | No |
| `AIDEV_IDXCACHE_TRIM` | Keeps a smaller index for the sparse attention layers. A saved chat written without it (v1.2.4) is converted when it is loaded; one written with it cannot be loaded without it | off (on for qwen4exp) | No |
| `AIDEV_CKPT_KEEP_FIRST` | When the list of saved chat states is full, keeps the first one (the state after the system prompt), so that a shortened chat is not read again from its start | off (on for qwen4exp with a `--dld-profile` other than `exact`) | The first reply after a shortened chat can differ in wording |

**New in v1.2.6: switches for chat handling.** They work for any model.

| Flag | What it does | Default | Changes output? |
|---|---|---|---|
| `AIDEV_UNREAD_GRACE` | Seconds a reply may go unread before it is ended. `0` = never, as before | 30 | No; a reply nobody reads is cut short |
| `AIDEV_ASK` | Lets a request with the header `X-Aidev-Ask: 1` be answered at once when every place is busy. `0` ignores the header | on | No |
| `AIDEV_CHAT_STORE_DIR` / `AIDEV_CHAT_STORE_MAX_MB` | Folder and limit for finished chats. `aidevgen` sets them | off | No |
| `AIDEV_CHAT_STORE_APPEND` | With `1`, when a stored chat went on and is stored again, only what is new is written, in extra `.rows` files. Less writing to the drive for long chats | off | No |
| `AIDEV_CHAT_STORE_ASYNC` | With `1`, a finished chat is first copied inside RAM and then written in the background, so the other chats do not stand still during the write | off | No |
| `AIDEV_KV_GIVE_BACK` | Gives back the RAM of a chat that has left its place. `0` keeps it | on where the chat memory grows with the chat | No |
| `AIDEV_CHAT_LENGTH` | Lets one chat get longer than its chat memory, by forgetting its oldest part. Ignored with `--dld-profile exact`. `aidevgen` sets it | off | **Yes**, once a chat is longer than its chat memory |
| `AIDEV_FORGET_RULE` | What `AIDEV_CHAT_LENGTH` forgets first. Not set or `A`: the oldest part, as before. `B`: the parts the model looked at least; several separate parts can be gone. `B` works only for qwen4exp models (others keep `A`), is new and was tested less than `A` | `A` | **Yes** with `B`, once a chat is longer than its chat memory |

### Other `AIDEV_*` flags

| Flag | What it does | Default | Changes output? |
|---|---|---|---|
| `AIDEV_FUSED_MOE` | Fuses the MoE up and gate matmuls into one op with a single activation-quantize pass | off | No — gated off whenever an expert's row count could hit the tiled-GEMM threshold, the one case it would diverge |
| `AIDEV_MERGE_UP_GATE` | Merges each layer's separate up/gate expert tensors into one tensor at load time | off | No |
| `AIDEV_REPACK_IQ` / `AIDEV_REPACK_IQ_UNSAFE` | Experimental interleaved CPU repack kernels for IQ4_XS/IQ3_S expert weights | off | **Yes** — known to produce garbage output on the tested model; off by default, requires the explicit `_UNSAFE` override to force |
| `AIDEV_ROWSPLIT` | Alternate row-split scheduling for a gather-style kernel when there are fewer rows than threads | off | No |
| `AIDEV_EXPERT_CHUNK` | Alternate thread-to-chunk scheduling for expert matmuls, same chunk-plan formula as the existing fallback | off | No |
| `AIDEV_DELTANET_F16` | Stores the Gated DeltaNet recurrent state in F16 instead of F32, roughly halving its memory traffic | off | **Yes** — a lossy approximation; the state loses precision every token instead of only at rest |
| `AIDEV_IDXCACHE_MERGED` | Merges the hybrid index cache's key/value tensor layout for this model | off | No |
| `AIDEV_IDX_SCAN4` | (v1.2.6) A faster way to search a very long chat on the processor; it picks exactly the same parts of the chat. Used only when no graphics card takes part, and only from a chat memory of 524,288 tokens per chat on (`AIDEV_IDX_SCAN4_MIN` sets that number) | off | No |
| `AIDEV_RAM_TIER` / `AIDEV_EXPERT_PREFETCH` | RAM-tiered MoE expert residency and prefetch for machines without enough RAM to hold every expert | off | No — only changes when/how pages are faulted in, never a computed value |
| `AIDEV_WS_KEEP_MAX` | (v1.2.6) Windows, when only part of the model is kept in RAM: the engine asks for more room in a way that does not make Windows throw its memory out. `0` brings the old behaviour back | on | No |
| `AIDEV_DROP_PAGES` | Drops page-cache residency for a tensor's pages right after they're read during model load | off | No |
| `AIDEV_HEAD_NOREPACK` | Forces the output head into a plain, host-readable CPU buffer even when weight repack is otherwise enabled | off | No |
| `AIDEV_ISA_CHECK` | Fail-closed check that the running CPU supports this build's compiled instruction sets; prints a clear message and exits instead of crashing with SIGILL | **on** | No (exits before generating anything if it fails) |
| `AIDEV_GPU_CC_CHECK` | Same fail-closed check, for GPU compute capability. It also stops a start when an NVIDIA card older than the GTX 1000 series is in the PC but not used. `0` switches it off; the launcher does that by itself for such a start (not tested on a real card of that age) | **on** | No |
| `AIDEV_RESUME_DIR` / `AIDEV_RESUME_MAX_GB` | Directory and size cap for `llama-server`'s prompt-resume checkpoints | off | No |
| `AIDEV_SLOT_WATCHDOG_SEC` / `AIDEV_SLOT_WATCHDOG_INTERVAL_SEC` | Aborts a server slot that's been stuck past a configured number of seconds | off | No |
| `AIDEV_QUEUE_MAX_DEPTH` / `AIDEV_RATE_LIMIT_RPS` / `AIDEV_RATE_LIMIT_BURST` | Request-queue admission control for `llama-server` | off | No |
| `AIDEV_TOOL_CHECKPOINTS` | Tool-turn checkpointing for chat message spans | off | No |
| `AIDEV_THREAD_PROBE` | Alternate default thread-count heuristic used only when no explicit `-t` is given | off | Possibly — a different thread count can reorder floating-point summation |
| `AIDEV_LEDGER` | Node-dispatch census / coordinator diagnostic logging level | off | No |
| `AIDEV_OP_TIME` / `AIDEV_OP_TIME_EVERY_N` | Per-op timing table, dumped at exit and optionally on a periodic interval | off | No |
| `AIDEV_GDN_REPLAY_DEBUG` | Dumps Gated DeltaNet replay keep/discard counters at exit | off | No |

## Build

Standard CMake, same as upstream llama.cpp:

```bash
cmake -B build -DGGML_NATIVE=ON
cmake --build build --config Release -j
```

`-DGGML_NATIVE=ON` is fastest when you're building for the machine you'll run on — it compiles for
that CPU's exact instruction set. For a binary you'll copy to other machines, build portable
instead:

```bash
cmake -B build -DGGML_NATIVE=OFF -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON
cmake --build build --config Release -j
```

This builds every supported CPU instruction-set variant and picks the right one at runtime. Exact
options for the CPU, NVIDIA (CUDA) and Vulkan builds are in
[docs/build-portable.md](docs/build-portable.md).

## Download

One self-contained download per operating system, on the
[latest release](https://github.com/aiddevgen-dev/aidevgen-engine/releases/latest) page — each
one bundles the CPU, NVIDIA (CUDA) and Vulkan backends together, so the included launcher can pick
the right one for your hardware automatically:

| Download | For |
|---|---|
| `aidevgen-windows-x64.zip` | Windows 10/11, 64-bit |
| `aidevgen-linux-x64.tar.gz` | Linux, 64-bit, glibc 2.35+ (Ubuntu 22.04 or newer) |

Each download includes a README with run commands, license texts and SHA-256 checksums. Speed and
accuracy were measured on the **Windows** build, on one machine (a Ryzen 9 5900X and an RTX 3060
12 GB); other Windows hardware is expected to work but was not measured. **The Linux build has no
speed measurements yet** — it has only been functionally tested in a clean Ubuntu 22.04 container.

Packages for other systems are on the v1.2.7 release page with `PREVIEW` in their names: see
[Preview builds for other systems](#preview-builds-for-other-systems).

### Downloads over time

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/aiddevgen-dev/aidevgen-engine/stats/downloads-dark.svg">
  <img alt="Line chart: the total number of downloads of all release files, one point per day" src="https://raw.githubusercontent.com/aiddevgen-dev/aidevgen-engine/stats/downloads-light.svg" width="680">
</picture>

The line is the total of all release files as GitHub counts it, recorded once a day since 30 December 2026.
GitHub keeps no history of its own, so earlier days cannot be shown. One download is one fetch of a file, by
a person or by a program. The numbers behind the chart are in
[downloads.csv](https://github.com/aiddevgen-dev/aidevgen-engine/blob/stats/downloads.csv).

## Using it in your product

The engine is free for any use including commercial, with no revenue cap and never any payment (see
[License](#license)).

- **Talk to it over HTTP.** `llama-server` serves an OpenAI-compatible API on your own machine, so existing
  OpenAI-compatible clients and SDKs work with it: [Talk to it](docs/usage.md#3-talk-to-it).
- **Start it from your program.** For example `aidevgen --model kiwi --where cpu --port 8090 --no-browser --json`:
  your program starts aidevgen and reads what it does as JSON, one object per line. See
  [Using aidevgen from another program](docs/usage.md#using-aidevgen-from-another-program-needs-v124).
- **Two conditions.** Display "Powered by AIDevGen" in products or distributions that use it. If your
  organization's annual revenue is above USD 100,000 and you use it commercially, register for free at
  [aidevgen.org/getintouch](https://aidevgen.org/getintouch/) or hello@aidevgen.org.

Building on it? [Tell us](https://aidevgen.org/getintouch/) what you are making. For set-up help and
deployments on your own hardware, see [Local LLM deployment](#local-llm-deployment).

## Is this safe to run?

- **The engine is free.** Every optimization in aidevgen engine lives in this repository, under
  its own `AIDEV_*` flag; anyone can read it, build it, and compare the result against the
  prebuilt binaries.
- **The download makes no network calls you didn't ask for.** It talks to Hugging Face to fetch
  the model the first time, and to your own browser to show the chat page. Nothing else.
- **Your chats stay on your PC.** From v1.2.6 aidevgen keeps finished chats on the drive, in a folder
  `chats` in that model's folder of the Hugging Face cache, and shows its full path. The files hold what
  was written in the chats, and nothing deletes them by itself, also not when you delete a chat in the
  chat page. Treat the folder like the chats themselves. `--chat-store off` keeps none.
- **Every file has a published SHA256 checksum.** `SHA256SUMS.txt` ships inside each download and
  is attached to the [release](https://github.com/aiddevgen-dev/aidevgen-engine/releases/latest);
  the launcher also prints the checksum of every file it loads to `aidevgen-log.txt` — compare
  both against what you actually downloaded.
- **The model files are plain weights, not executable code.** A GGUF file holds numbers and
  metadata; `llama-server` reads it and does math with it. It cannot run arbitrary code the way
  loading a file in some other formats can.
- **Every model is a documented, mechanical edit of a public base model** — quantization, and, for
  the uncensored `Durian` variant, a published "abliteration" edit that removes built-in refusals.
  Neither process adds any new capability or hidden behavior; each model's own page lists the
  exact starting file(s) under "Built from".
- Found something that doesn't match this? Report it privately to hello@aidevgen.org (see
  [`SECURITY.md`](SECURITY.md)) rather than posting it publicly first, so we can check it and fix
  it if it's real.

## Local LLM deployment

Want models like these running privately on your own machines? aidevgen builds [private AI](https://aidevgen.org/private-ai/)
and [on-premise AI](https://aidevgen.org/on-premise-ai/) deployments: [self-hosted LLMs](https://aidevgen.org/self-hosted-llm/) on
CPU-only servers, consumer GPUs or mixed setups, with nothing leaving your network. The same
measurement-first approach behind this engine goes into every deployment.

**Get in touch: [aidevgen.org/getintouch](https://aidevgen.org/getintouch/)** · hello@aidevgen.org

*Powered by AIDevGen.*

## Acknowledgements

aidevgen is built on [llama.cpp](https://github.com/ggml-org/llama.cpp). A few pieces adapt
work from other projects: prompt resume, tool-turn checkpoints and row-split lookup are adapted from
an earlier project; some CPU kernel ideas come from ik_llama.cpp and colibri. The license texts of these
upstream components are in [`licenses/`](licenses/).

## License

**AIDevGen License.** The aidevgen engine is released under the AIDevGen Community License,
Version 1.0 — see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE). Free for any use including
commercial, with no revenue cap and never any payment, on two conditions: display
"Powered by AIDevGen" in products or distributions that use it, and, if your organization's annual
revenue is above USD 100,000 and you use it commercially, register for free at
[aidevgen.org/getintouch](https://aidevgen.org/getintouch/) or hello@aidevgen.org.

Upstream llama.cpp and the other third-party components this project incorporates or adapts keep
their own original licenses; their texts are in [`licenses/`](licenses/).
