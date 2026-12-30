# Run a local LLM on Android with Termux

This page is for people who want to try the aidevgen engine, a free local LLM engine built on llama.cpp, on
an Android device with an ARM64 processor. There are two **preview** packages, made for a terminal app such as
Termux. An automatic build compiled them. **Nothing in them was ever started: not on a build machine and not
on a real device. You may be the first.** We do not know yet if they work at all. We ourselves have run only
the Windows x64 download (on one PC) and the Linux x64 download (processor only, in an Ubuntu 22.04
container). If you like to try new things, please try it and tell us what happened, also when it simply works.
A report that says it does not start is useful too.

## What to download

| File | What it is for |
|---|---|
| `aidevgen-1.2.7-android-arm64-PREVIEW.tar.gz` | Android (ARM64), the processor |
| `aidevgen-1.2.7-android-arm64-opencl-PREVIEW.tar.gz` | Android (ARM64) with OpenCL for Adreno graphics |

Both are on the
[v1.2.7 release page](https://github.com/aiddevgen-dev/aidevgen-engine/releases/tag/v1.2.7).
Each holds the engine (`llama-server` and the other engine programs) and the launcher (`aidevgen`). If you are
not sure, start with the first one.

## Before you start

- An Android device with an ARM64 processor.
- A terminal app such as Termux.
- For the OpenCL package: Adreno graphics.
- The models are large: from about 17 GB (Ternberry) to about 34 GB (Mango). Keep at least 40 GB of space
  free before the first run.
- The packages have no separate text about what else must be installed. A card library needs the card maker's
  run-time files of the matching version.

## Start it

We have no steps that were made for Android. The commands below are the ones we use on Linux. The files are
not inside a folder of their own, so make a new folder, move the downloaded file into it, and type there:

```
tar -xzf aidevgen-1.2.7-android-arm64-PREVIEW.tar.gz
./aidevgen --help
./aidevgen --dothemath
```

These two show whether the programs start at all. If they do, start the launcher:

```
./aidevgen
```

On other systems it shows the setup it picked, you press Enter, and it downloads the model. The chat page is
at `http://127.0.0.1:8080` (or the next free port up to 8089); open that address in your browser if it does
not open by itself. We have not seen any of this on Android.

With the OpenCL package, to ask for the graphics:

```
./aidevgen --library opencl
./aidevgen --benchmark --library opencl
```

Without the launcher:

```
./llama-server --list-devices
./llama-server -m <model file>
```

Each package also holds `README-UNTESTED.txt`. The name has stayed; please read it. Keep the file
`draft_vocab_65536.txt` next to the programs.

## What the launcher does with this card

- By itself the launcher does not pick graphics that share the memory with the processor, and it does not
  pick an OpenCL card.
- With the OpenCL package the graphics are listed as an "untested card type". They are used when you ask:
  `--library opencl`, or `--where gpu` on a device with no other usable card.
- They get no speed estimate. After `--benchmark` has measured such a setup, the measured speed is shown.
- Where the graphics share the memory, the whole model goes on the graphics or on the processor, never a part
  on each.
- If the start on the graphics fails, the launcher goes on with the processor.
- With OpenCL the chat memory stays at 16 bit unless you type `--chat-bits`.

More in the [usage guide](../usage.md#other-card-types-v127).

## Limits we know of

- Nothing in these two packages was ever started.
- The launcher's code for Android is new and has not run on a real device.
- OpenCL cannot compute the weight format of some models on the graphics. Then the processor does the work,
  and aidevgen says so.
- A model does not have to fit in memory completely. It stays on the drive. We promise no speed for devices
  with little memory.
- No speed figure is published for Android. Measure yours with `./aidevgen --benchmark`. What we measured on
  our own PC is under [Measured speed](../../README.md#highlights).

## Tell us what happened

Open the [issue forms](https://github.com/aiddevgen-dev/aidevgen-engine/issues/new/choose) and choose
"I tried a preview build". Please tell us:

- your device, its chip and RAM
- the Android version, and the terminal app you used
- the file you downloaded
- whether it started
- whether the graphics were used, or the processor did the work
- the file `aidevgen-log.txt`, saved next to the launcher. It can show folder names of your device, so remove
  what you do not want to share.
- if it did not start: the commands you typed and the exact text of the message

A report is welcome also when it simply works. Every report moves a build from "preview" to "tested".

Want this set up on your own hardware, or built into your product? aidevgen builds private AI and on-premise AI deployments: [get in touch](https://aidevgen.org/getintouch/).
