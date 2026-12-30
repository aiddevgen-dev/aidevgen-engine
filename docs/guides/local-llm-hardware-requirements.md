# Local LLM hardware requirements: what you need to run Qwen4-35B-A3B

This page says what a PC needs to run the model Qwen4-35B-A3B with the aidevgen engine, which is free and
built on llama.cpp. We have run it on one Windows 10 PC (Ryzen 9 5900X, RTX 3060 12 GB, 64 GB RAM), and the
Linux download on the processor only, in an Ubuntu 22.04 container. Cases with little RAM or a small card
were tried only as stand-ins on that PC, not on real small PCs.

## What to download

From the [newest release](https://github.com/aiddevgen-dev/aidevgen-engine/releases/latest):

| Your system | File |
|---|---|
| Windows 10 or 11, 64-bit | `aidevgen-windows-x64.zip` |
| Linux, 64-bit, glibc 2.35+ (Ubuntu 22.04 or newer) | `aidevgen-linux-x64.tar.gz` |

## Before you start

- At least 40 GB of free disk space.
- An internet connection for the first model download.
- With a graphics card: its normal driver. On Linux, an NVIDIA card needs NVIDIA's proprietary driver, and an
  AMD or Intel card needs the Vulkan loader and the Mesa Vulkan driver (on Ubuntu and Debian `libvulkan1` and
  `mesa-vulkan-drivers`).

## Start it

Extract the download. Open a terminal in the extracted folder and ask aidevgen what your PC can do:

```
aidevgen --dothemath
aidevgen --dothemath --details
```

In Windows PowerShell write `.\aidevgen`, and on Linux `./aidevgen`, where this says `aidevgen`.

`--dothemath` shows every choice for your PC, with how fast each is expected to be (an estimate). Add
`--details` to see why. From v1.2.5 it also shows the longest chat of each choice, and uses the speed your PC
measured itself with `--benchmark` (from v1.2.6 also the one measured when a setup first starts). Type a
number to start a choice, or T and a number to measure it first.

## How much RAM do I need to run a local LLM?

A model does not have to fit in memory completely. It stays on the drive, and each word needs only a small
part of it. Memory size decides how fast it runs, not whether it runs. With little RAM, replies are slow, and
much slower from a hard disk than from an SSD. No speed is promised for PCs with little memory. See
[Low-memory PCs](../usage.md#low-memory-pcs).

## What the launcher tells you: four answers

For a setup, aidevgen gives one of four answers:

- **full speed**
- **slower:** part of the model is read from the drive
- **very slow**
- **cannot run**

The only thing that stops a start is no room on the drive for the download.

## How much disk space do I need?

| Model | Download |
|---|---|
| Mango | about 34 GB |
| Cherry | about 31 GB |
| Durian | about 27 GB |
| Kiwi (experimental, lower quality) | about 21 GB |
| Ternberry (lower quality) | about 17 GB |

Have at least 40 GB free before the first run, whichever model aidevgen picks. If a setup does not start,
aidevgen tries the next lower one by itself and says so. If that one uses another model, it is a separate
download, so keep room for it. From v1.2.6 finished chats are kept on the same drive too.
`--chat-store-size` sets how much room they may take, and `--chat-store off` keeps none.

## Do I need a graphics card?

No. aidevgen runs on the processor alone, and picks that by itself on a PC with no usable card. The Windows
and Linux downloads use NVIDIA cards through CUDA, and AMD or Intel cards through Vulkan. We have run Vulkan
only on our NVIDIA card, not on an AMD or Intel card.

aidevgen does not pick graphics built into the processor (integrated graphics) by itself. From v1.2.7 you can
ask for them; the screen then says "untested card type". See
[other card types](../../README.md#other-card-types-v127).

## Which processor do I need?

The two downloads are for 64-bit (x64) PCs. The engine holds fourteen processor libraries and picks one for
your processor. Most of the processor speed-up needs a processor with AVX2. For ARM processors and Macs there
are [preview packages](../../README.md#preview-builds-for-other-systems), not yet run on a real device. If
you own one, please try it and tell us what happened, also when it simply works.

## Your PC and what aidevgen does

| Your PC | What aidevgen does |
|---|---|
| No graphics card | Runs on the processor, and picks that by itself |
| Only graphics built into the processor | Runs on the processor, unless you ask for the graphics or have measured them |
| NVIDIA card, GTX 10-series to RTX 50-series | Picks between the card (CUDA) and the processor |
| AMD or Intel card | Picks between the card (Vulkan) and the processor |
| NVIDIA card older than the GTX 1000 series | Starts on the processor or another card (not tested on such a card) |
| Too little memory to hold the model | Reads part of it from the drive |
| No room on the drive for the download | Does not start |

## Limits we know of

- The speed shown before the first start is an estimate made from one PC. It is too high for processors
  without AVX2, and it can be too low with 4 cores, with Vulkan and with 8 GB of RAM.
- A PC with 16 GB of RAM and a small page file of fixed size may fail to start a setup that aidevgen calls
  full speed. This is not confirmed on such a PC.
- Not tested by us: any other graphics card, two cards, a real 4-core PC, a real PC with little RAM.
- A longer chat takes more memory. The usual length is `--context 8k`.

Speed: see [Measured speed](../../README.md#highlights) for our PC, and run `aidevgen --benchmark` on yours.
To choose a model, see [which model fits your PC](../guides/best-local-llm-for-your-pc.md).

## Tell us what happened

Use the [issue forms](https://github.com/aiddevgen-dev/aidevgen-engine/issues/new/choose). A report is
welcome also when it simply works: choose "It runs on my PC" and name your processor, RAM and card.

Want this set up on your own hardware, or built into your product? aidevgen builds private AI and on-premise AI deployments: [get in touch](https://aidevgen.org/getintouch/).
