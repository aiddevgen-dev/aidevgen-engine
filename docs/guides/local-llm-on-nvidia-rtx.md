# Run a local LLM on an NVIDIA GeForce RTX or GTX card

This page is for running Qwen4-35B-A3B on an NVIDIA GeForce card with the aidevgen engine, which is free and
built on llama.cpp. The download is listed for cards from the GTX 10-series to the RTX 50-series. We have run
it on one of them only, an RTX 3060 12 GB, on Windows 10. We have not run the current release on an NVIDIA
card under Linux.

## What to download

Get one file from the [newest release](https://github.com/aiddevgen-dev/aidevgen-engine/releases/latest):
`aidevgen-windows-x64.zip` for Windows 10 or 11, or `aidevgen-linux-x64.tar.gz` for Linux with glibc 2.35+
(Ubuntu 22.04 or newer). Both are 64-bit. The launcher fetches the model at the first start.

## Before you start

- Windows: the normal NVIDIA graphics driver.
- Linux: NVIDIA's proprietary driver.
- At least 40 GB of free disk space.
- Close programs that use the graphics card: games, video players and editors, screen recorders, overlays,
  browser tabs that play video. aidevgen sizes its cache on the card from the video memory that is free when
  it starts. Close other big memory users too.
- On a laptop, plug in the charger and set the power mode that gives the most performance.

## Start it

Windows: extract the zip with "Extract All", then double-click `aidevgen.exe`.
The [Windows page](../guides/install-local-llm-on-windows.md) has every step.

Linux:

```sh
tar -xzf aidevgen-linux-x64.tar.gz
cd aidevgen
./aidevgen
```

The launcher picks a setup and shows it. Press Enter to start it.

## Which model for an RTX or GTX card

The model recommended for a graphics card is Cherry, a download of about 31 GB. aidevgen picks a model by
itself. To start Cherry by name, type `aidevgen --model cherry`. In Windows PowerShell write `.\aidevgen`,
and on Linux `./aidevgen`. The [models page](../guides/best-local-llm-for-your-pc.md) lists the others.

## GPU only, or GPU and RAM together

| Option | Meaning |
|---|---|
| `--where gpu` | Everything a word needs is on the graphics card |
| `--where hybrid` | The graphics card computes, with RAM behind it |
| `--where cpu` | Processor only; the model is read into RAM |

If the card cannot hold what `--where gpu` needs, aidevgen does not stop. It runs with the next setup down
(hybrid, or the processor) and says so.

With no profile named, aidevgen uses `exact` (the model's own output) where an NVIDIA card does the work.
From v1.2.6, for a chat longer than 8k it can take `balanced` when `exact` has too little room for the chat.
See [Pick a profile](../usage.md#pick-a-profile).

## Graphics card with little video memory

Any card size is accepted. From v1.2.5, when the card cannot hold everything, aidevgen gives things up in a
fixed order, only as far as needed, and says which. Small cards were tried only as stand-ins on one 12 GB
card, not on real small cards. `aidevgen --dothemath` shows every choice for your PC.

## Run llama-server yourself on an NVIDIA card

The launcher already applies these settings. The usage guide calls them the "max-speed" setup, in
[part 2](../usage.md#2-the-fastest-way-to-run-llama-server-yourself): the model's layers on the card, the
routed experts in system RAM with the most used ones cached on the card, flash attention and speculative
decoding (guessing words ahead). On Windows, save this as a `.bat` file in the aidevgen folder:

```bat
cd /d "%~dp0"
"%~dp0llama-server.exe" -hf aidevgen/Cherry-Qwen4-35B-A3B-GPU-GGUF -dev CUDA0 ^
  -ngl 99 -ot "per_layer_token_embd.weight=CPU" -lm none --lazy-mode off -nr --jinja -np 1 ^
  -c 8192 -t 1 -tb 8 --poll 0 -fa on -ub 1024 --dld-profile exact ^
  --port 8080 --host 127.0.0.1 --cors-origins localhost ^
  -ot "blk\.40\.ffn_.*_exps=CUDA0" ^
  -cmoe --moe-cache-mib 7056 --moe-cache-cpu-share 0 ^
  --spec-type draft-mtp,ngram-mod --spec-draft-n-max 2 --spec-draft-p-min 0 --spec-draft-n-ubatch 32
pause
```

Linux:

```sh
cd "$(dirname "$0")"
./llama-server -hf aidevgen/Cherry-Qwen4-35B-A3B-GPU-GGUF -dev CUDA0 \
  -ngl 99 -ot "per_layer_token_embd.weight=CPU" -lm none --lazy-mode off -nr --jinja -np 1 \
  -c 8192 -t 1 -tb 8 --poll 0 -fa on -ub 1024 --dld-profile exact \
  --port 8080 --host 127.0.0.1 --cors-origins localhost \
  -ot "blk\.40\.ffn_.*_exps=CUDA0" \
  -cmoe --moe-cache-mib 7056 --moe-cache-cpu-share 0 \
  --spec-type draft-mtp,ngram-mod --spec-draft-n-max 2 --spec-draft-p-min 0 --spec-draft-n-ubatch 32
```

- `--moe-cache-mib 7056` suits a 12 GB card. Use your free video memory in MiB minus 4000. If that is below
  1500, add `--moe-cache-cpu-share 0.25` and use `-t 6 -tb 6`.
- `-t 1` is on purpose: the card does the work. The `-ot` line must come before `-cmoe`.
- Out of memory on the card: lower `--moe-cache-mib`.

## NVIDIA cards older than the GTX 1000 series

The launcher does not stop on such a PC. It starts on the processor or on another card. If you run
`llama-server` yourself, it stops at start when such a card is in the PC, even when it is not used. Set
`AIDEV_GPU_CC_CHECK=0` first (Windows: `set AIDEV_GPU_CC_CHECK=0`, Linux: `export AIDEV_GPU_CC_CHECK=0`) and
use `-dev Vulkan0` or `-dev none`, or build from source for your card. This was not tested on a real card of
that age.

## Limits we know of

- Not tested by us: any other graphics card than the RTX 3060 12 GB, two or more cards, cards with 16 GB or
  more.
- The speed shown before the first start is an estimate made from one PC.
- The Linux download has no speed measurements.

What we measured on our own card is under [Measured speed](../../README.md#highlights). Measure yours with
`aidevgen --benchmark`.

## Tell us what happened

Use the [issue forms](https://github.com/aiddevgen-dev/aidevgen-engine/issues/new/choose). A report is
welcome also when it simply works: choose "It runs on my PC" and name your card.

Want this set up on your own hardware, or built into your product? aidevgen builds private AI and on-premise AI deployments: [get in touch](https://aidevgen.org/getintouch/).
