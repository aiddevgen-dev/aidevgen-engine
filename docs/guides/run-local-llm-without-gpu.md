# Run a local LLM without a GPU: Qwen4-35B-A3B on the processor alone

This page is for a PC with no graphics card: how to run the model Qwen4-35B-A3B on the processor alone, with
the aidevgen engine, which is free and built on llama.cpp. We have run it that way on one Windows 10 PC
(Ryzen 9 5900X, 64 GB RAM), and the Linux download on the processor only, in an Ubuntu 22.04 container. We
have not run it on other real hardware.

## What to download

Get one file from the [newest release](https://github.com/aiddevgen-dev/aidevgen-engine/releases/latest):

| Your system | File |
|---|---|
| Windows 10 or 11, 64-bit | `aidevgen-windows-x64.zip` |
| Linux, 64-bit, glibc 2.35+ (Ubuntu 22.04 or newer) | `aidevgen-linux-x64.tar.gz` |

You do not download a model by hand. aidevgen fetches it at the first start.

For ARM computers and Macs there are
[preview packages](../../README.md#preview-builds-for-other-systems). They have not yet been run on a real
device, so you may be the first. If you own one, please try it and tell us what happened, also when it simply
works.

## Before you start

- At least 40 GB of free disk space.
- An internet connection for the first model download.
- On Linux: glibc 2.35 or newer.

A model does not have to fit in memory completely. It stays on the drive, and each word needs only a small
part of it. Memory size decides how fast it runs, not whether it runs.

## Start it

On Windows:

1. Right-click the downloaded zip and choose "Extract All".
2. Open the extracted folder and double-click `aidevgen.exe`.
3. If a blue "Windows protected your PC" screen shows, see the
   [Windows page](../guides/install-local-llm-on-windows.md).

On Linux:

```sh
tar -xzf aidevgen-linux-x64.tar.gz
cd aidevgen
./aidevgen
```

The launcher looks at your PC, picks a setup and shows it. Press Enter to start it. On a PC with no usable
graphics card it picks the processor by itself. The chat page opens in your browser at
`http://127.0.0.1:8080`, or at the next free port up to 8089. Keep the window open while you chat.

You can also name the choice yourself:

```
aidevgen --where cpu
aidevgen --model mango --where cpu
```

In Windows PowerShell write `.\aidevgen`, and on Linux `./aidevgen`, where this says `aidevgen`.
`--where cpu` means processor only: the model is read into RAM.

If your PC has only graphics built into the processor, aidevgen does not pick them by itself. It uses the
processor, unless you ask for them or have measured such a setup with `--benchmark`.

## Which model to run on a processor

| Model | Use it for | Size |
|---|---|---|
| Mango | CPU inference (recommended) | ~34 GB |
| Durian | Uncensored CPU inference. Never picked automatically: ask for it by name | ~27 GB |
| Kiwi | Low-RAM machines (experimental, lower quality) | ~21 GB |
| Ternberry | Smallest download (ternary, lower quality) | ~17 GB |

Start one with `aidevgen --model NAME`. See [which model fits your PC](../guides/best-local-llm-for-your-pc.md).

## Profiles: quality against speed

A profile says how many of the 8 experts (parts of the model) are used for each word: fewer experts, less
work, more speed. Where an NVIDIA card does not do the work, aidevgen takes `balanced` by itself, which has a
small measured quality cost, and `--profile exact` gives the model's own output, unchanged. See
[Pick a profile](../usage.md#pick-a-profile).

## How to make a local LLM faster on a CPU-only PC

- Speed on the processor is mostly limited by memory bandwidth. RAM installed as a matched pair or set (dual
  channel or more) helps.
- Check that your RAM runs at its rated speed. The BIOS settings for that are XMP (Intel) or EXPO (AMD).
- Keep the model cache on an SSD. Loading is faster, and it also matters for speed when the model does not
  fit in memory completely.
- Close other heavy programs, and run one copy at a time.
- On a laptop, plug in the charger and set the power mode that gives the most performance.
- If it seems slow, open `aidevgen-log.txt`, next to the launcher. It names what the launcher picked and the
  processor code path.

The README has the same [speed tips](../../README.md#get-the-highest-toks).

## How to measure the speed of your own PC

```
aidevgen --benchmark
aidevgen --dothemath
```

`--benchmark` measures your PC and writes the result to `aidevgen-benchmark.txt`, next to `aidevgen-log.txt`.
`--dothemath` shows every choice for your PC, with how fast each is expected to be. Those are estimates,
except where it says that your PC measured one. What we measured on our own processor is under
[Measured speed](../../README.md#highlights).

## Local LLM on a PC with few cores or little RAM

- Few cores: memory bandwidth, not core count, is usually the real limit. The launcher picks the number of
  physical cores by itself. If you run `llama-server` yourself, set `-t` to the physical cores, not the
  threads. See the part "Low-core-count PCs" in
  [the usage guide](../usage.md#2-the-fastest-way-to-run-llama-server-yourself).
- Little RAM: the model still runs. Part of it is read from the drive, so replies are slow, and much slower
  from a hard disk than from an SSD. [Low-memory PCs](../usage.md#low-memory-pcs) has a hand-run setup with
  Kiwi, the smaller, lower-quality model.

## Limits we know of

- We have measured speed on one PC only. The Linux download has no speed measurements.
- The speed shown before the first start is an estimate made from one PC. It is too high for processors
  without AVX2, and it can be too low with 4 cores and with 8 GB of RAM.
- We have not run it on a real 4-core PC or on a real PC with little RAM.
- A PC with 16 GB of RAM and a small page file of fixed size may fail to start a setup that aidevgen calls
  full speed. This is not confirmed on such a PC.
- A long text is read far more slowly on the processor than on a graphics card.

## Tell us what happened

Use the [issue forms](https://github.com/aiddevgen-dev/aidevgen-engine/issues/new/choose). A report is
welcome also when it simply works: choose "It runs on my PC". If something fails, choose "Something does not
start or is wrong" and add `aidevgen-log.txt`.

Want this set up on your own hardware, or built into your product? aidevgen builds private AI and on-premise AI deployments: [get in touch](https://aidevgen.org/getintouch/).
