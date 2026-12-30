# Run a local LLM on a Mac: Apple Silicon (M1 and later) or Intel

This page is for Mac owners. The aidevgen engine is a free local LLM engine built on llama.cpp. For Macs
there are two **preview** packages, one for Apple processors and one for Intel processors. An automatic build
compiled them. Each was started on a build machine with a tiny model and the launcher (the Apple one on an M1
build machine). **Neither has been run on a real Mac yet, so you may be the first.** We ourselves have run
only the Windows x64 download (on one PC) and the Linux x64 download (processor only, in an Ubuntu 22.04
container). If you own a Mac, please try it and tell us what happened, also when it simply works.

## What to download

| File | What it is for |
|---|---|
| `aidevgen-1.2.7-macos-arm64-PREVIEW.tar.gz` | Mac with an Apple processor (M1 and later) |
| `aidevgen-1.2.7-macos-x64-PREVIEW.tar.gz` | Mac with an Intel processor, processor only |

Both are on the
[v1.2.7 release page](https://github.com/aiddevgen-dev/aidevgen-engine/releases/tag/v1.2.7).
Each holds the engine (`llama-server` and the other engine programs) and the launcher (`aidevgen`).

## Before you start

- macOS 13.3 or newer.
- For the Intel package: a processor with AVX2. Every Intel Mac that can run macOS 13.3 has it.
- At least 40 GB of free disk space. The launcher downloads the model on the first start.
- The programs are not signed with an Apple developer account. See below if macOS refuses to start them.
- The package holds `MAC-NEEDS.txt` and `README-UNTESTED.txt` (that name has stayed). Please read both.

## Start it

The files are not inside a folder of their own. Make a new folder and move the downloaded file into it. Then
open the Terminal in that folder:

```
tar -xzf aidevgen-1.2.7-macos-arm64-PREVIEW.tar.gz
./aidevgen
```

On an Intel Mac use the `macos-x64` file name. aidevgen shows the setup it picked for your Mac; press Enter to
start it. It then downloads the model. The chat page is at `http://127.0.0.1:8080` (or the next free port up
to 8089); open that address in your browser if it does not open by itself.

If macOS refuses to start the programs after a download, this command takes the block off the folder. We have
not tried it:

```
xattr -dr com.apple.quarantine <this folder>
```

Other things to type:

```
./aidevgen --help
./aidevgen --dothemath
./aidevgen --benchmark
```

On an Apple processor you can also ask for the chip's graphics:

```
./aidevgen --library metal
./aidevgen --where gpu
./aidevgen --benchmark --library metal
```

Without the launcher:

```
./llama-server -m <model file> -ngl 99
```

## What the launcher does with this card

- By itself, the launcher plans for the processor on a Mac.
- On an Apple processor it lists the Mac's graphics (Metal) as an "untested card type". It gets no speed
  estimate and is used only when you ask: `--library metal` or `--where gpu`.
- `./aidevgen --dothemath` shows every setup, the ones for the graphics last.
- The graphics share the memory with the processor. The launcher puts the whole model on one of the two,
  never a part on each.
- If the start on the graphics fails, it goes on with the processor.
- After `--benchmark` has measured a setup on the graphics, the measured speed is shown and aidevgen can
  pick that setup by itself.
- With the graphics, the chat memory stays at 16 bit unless you type `--chat-bits`.
- The Intel package has no Metal library, so its launcher plans for the processor only.

More in the [usage guide](../usage.md#other-card-types-v127).

## Limits we know of

- The launcher's Mac code is new. It has never been used with a real model on a real Mac.
- Metal cannot compute the weight format of some models on the graphics. Then the processor does the work,
  and aidevgen says so.
- On a Mac the whole chat memory is taken at the start, not as the chat grows.
- The speed that aidevgen shows before the first start is an estimate made from one PC's measurements.
  No speed figure is published for a Mac. Measure yours with `./aidevgen --benchmark`. What we measured on
  our own PC is under [Measured speed](../../README.md#highlights).

## Tell us what happened

Open the [issue forms](https://github.com/aiddevgen-dev/aidevgen-engine/issues/new/choose) and choose
"I tried a preview build". Please tell us:

- your Mac, its processor and RAM
- the macOS version
- the file you downloaded
- whether it started
- whether the graphics were used, or the processor did the work
- the file `aidevgen-log.txt`, saved next to the launcher. It can show folder names of your Mac, so remove
  what you do not want to share.

If macOS refused to start the programs, say if the command above helped. A report is welcome also when it
simply works. Every report moves a build from "preview" to "tested".

Want this set up on your own hardware, or built into your product? aidevgen builds private AI and on-premise AI deployments: [get in touch](https://aidevgen.org/getintouch/).
