# Linux on RISC-V, IBM Z (s390x), POWER (ppc64le) and LoongArch

This page is for owners of these four kinds of Linux machine. The aidevgen engine is a free local LLM engine
built on llama.cpp. There is one **preview** package for each, compiled by an automatic build. For POWER
(ppc64le) and RISC-V (riscv64), only the engine was started, under an emulator. For IBM Z (s390x) and
LoongArch, nothing was started. The launcher was not started for any of the four. **None of these packages has
been run on a real device of its kind, so you may be the first.** We ourselves have run only the Windows x64
download (on one PC) and the Linux x64 download (processor only, in an Ubuntu 22.04 container). If you own
such a machine, please try it and tell us what happened, also when it simply works.

## What to download

| File | What it is for |
|---|---|
| `aidevgen-1.2.7-linux-riscv64-PREVIEW.tar.gz` | Linux on RISC-V. It cannot download a model |
| `aidevgen-1.2.7-linux-s390x-PREVIEW.tar.gz` | Linux on IBM Z. It cannot download a model |
| `aidevgen-1.2.7-linux-ppc64le-PREVIEW.tar.gz` | Linux on POWER |
| `aidevgen-1.2.7-linux-loongarch64-PREVIEW.tar.gz` | Linux on LoongArch. It cannot download a model |

All are on the [v1.2.7 release page](https://github.com/aiddevgen-dev/aidevgen-engine/releases/tag/v1.2.7).
Each holds the engine (`llama-server` and the other engine programs) and the launcher (`aidevgen`). These
four packages have no graphics card library: the processor does the work.

## Before you start

**Processor**

- IBM Z: the processor libraries start at IBM z15.
- LoongArch: you need a processor with LASX.
- RISC-V and POWER: no special processor requirement is stated.

**System**

- RISC-V, IBM Z and POWER: a system of the age of Ubuntu 24.04 or newer.
- LoongArch: we cannot tell you which system version is needed. If a program does not start, send us the
  exact message.
- IBM Z and POWER: the OpenMP run-time library (`libgomp1` on Debian and Ubuntu). The RISC-V and LoongArch
  packages do not use OpenMP.

**The model**

- RISC-V, IBM Z and LoongArch have no HTTPS in them, so they cannot download a model. Get a model file on
  another computer and put it on the machine yourself. The models are at
  [huggingface.co/aidevgen](https://huggingface.co/aidevgen).
- The models are large: from about 17 GB to about 34 GB. Keep at least 40 GB of disk space free before the
  first run.
- We have not tried any of these models on these processors.

## Start it

The files are not inside a folder of their own. Make a new folder, move the downloaded file into it, and type
there (with the name of your file):

```
tar -xzf aidevgen-1.2.7-linux-riscv64-PREVIEW.tar.gz
./llama-server --version
```

On RISC-V, IBM Z and LoongArch, start the engine with your model file:

```
./llama-server -m <model file>
```

`llama-server` serves an OpenAI-compatible API on your own machine. See
[Talk to it](../usage.md#3-talk-to-it).

On POWER you can try the launcher:

```
./aidevgen
./aidevgen --dothemath
./aidevgen --benchmark
```

On the other three, `./aidevgen --help` and `./aidevgen --dothemath` are worth a try: tell us what they show.

Each package also holds `README-UNTESTED.txt`. The name has stayed; please read it. Keep the file
`draft_vocab_65536.txt` next to the programs.

## Limits we know of

- Nothing here ran on a real machine of these kinds.
- The IBM Z and LoongArch programs were never started at all.
- The launcher was never started for any of the four.
- RISC-V, IBM Z and LoongArch cannot download a model.
- No speed figure is published for these processors. What we measured on our own PC is under
  [Measured speed](../../README.md#highlights).

## Tell us what happened

Open the [issue forms](https://github.com/aiddevgen-dev/aidevgen-engine/issues/new/choose) and choose
"I tried a preview build". Please tell us:

- your machine or board, its processor and RAM
- the Linux distribution and its version
- the file you downloaded
- whether it started
- whether a graphics card was used (for these packages: "This device has no graphics card for it", or
  "No, the processor did the work")
- the model file you used
- the file `aidevgen-log.txt`, if you used the launcher. It is saved next to the launcher and can show folder
  names of your machine, so remove what you do not want to share.

If a program does not start, the exact text of the message helps most. A report is welcome also when it
simply works. Every report moves a build from "preview" to "tested".

Want this set up on your own hardware, or built into your product? aidevgen builds private AI and on-premise AI deployments: [get in touch](https://aidevgen.org/getintouch/).
