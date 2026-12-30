# Which model is best for your PC? Mango, Cherry, Durian, Kiwi or Ternberry

This page helps you choose between the five ready-made models of Qwen4-35B-A3B for the aidevgen engine, which
is free and built on llama.cpp. You do not have to choose: aidevgen picks a model and a setup for your PC. We
have run the engine on one Windows 10 PC (Ryzen 9 5900X, RTX 3060 12 GB, 64 GB RAM), and the Linux download
on the processor only, in an Ubuntu 22.04 container. We have not run it on other real hardware.

## What to download

Download the engine only, from the
[newest release](https://github.com/aiddevgen-dev/aidevgen-engine/releases/latest):
`aidevgen-windows-x64.zip` for Windows 10 or 11 (64-bit), or `aidevgen-linux-x64.tar.gz` for Linux (64-bit,
glibc 2.35+). The launcher fetches the model at the first start and reuses the saved copy later.

## Before you start

- At least 40 GB of free disk space, whichever model you take.
- Each other model you try is a separate download, so keep room for it.
- An internet connection for the first download of each model.

## Start it

Extract the download, open a terminal in the extracted folder, and type one of these:

```
aidevgen
aidevgen --model mango
aidevgen --model cherry
aidevgen --model durian
aidevgen --model kiwi
aidevgen --model ternberry
```

`aidevgen` alone picks a setup for this PC and shows it; press Enter to start it. `--model NAME` starts that
model by name, without the selection screen. In Windows PowerShell write `.\aidevgen`, and on Linux
`./aidevgen`, where this says `aidevgen`.

## The five GGUF models, their size and use

| Model | Use it for | Size |
|---|---|---|
| [Mango](https://huggingface.co/aidevgen/Mango-Qwen4-35B-A3B-GGUF) | CPU inference (recommended) | ~34 GB |
| [Cherry](https://huggingface.co/aidevgen/Cherry-Qwen4-35B-A3B-GPU-GGUF) | GPU max speed (recommended) | ~31 GB |
| [Durian](https://huggingface.co/aidevgen/Durian-Qwen4-35B-A3B-Uncensored-GGUF) | Uncensored CPU inference | ~27 GB |
| [Kiwi](https://huggingface.co/aidevgen/Kiwi-Qwen4-35B-A3B-1bit-GGUF) | Low-RAM machines (experimental, lower quality) | ~21 GB |
| [Ternberry](https://huggingface.co/aidevgen/Ternberry-Qwen4-35B-A3B-Ternary-GGUF) | Smallest download (ternary, lower quality) | ~17 GB |

All five are Qwen4-35B-A3B, a mixture-of-experts model with 35B parameters, of which about 3B are active.

## Which model should I pick?

- **No graphics card:** Mango. More on the
  [page for PCs without a GPU](../guides/run-local-llm-without-gpu.md).
- **A graphics card:** Cherry. More on the
  [page for NVIDIA cards](../guides/local-llm-on-nvidia-rtx.md).
- **Uncensored answers:** Durian.
- **A PC with little RAM:** Kiwi. It is experimental and has lower quality.
- **The smallest download:** Ternberry. It has lower quality.

`aidevgen --dothemath` shows every choice for your PC, with how fast each is expected to be (an estimate).
The file `aidevgen-log.txt`, next to the launcher, says what aidevgen picked.

## Durian: the uncensored model

Durian is never picked automatically. You ask for it by name, with `aidevgen --model durian`. It is made with
a published "abliteration" edit that removes built-in refusals.

## Are model files safe to open?

The model files are plain weights, not executable code. A GGUF file holds numbers and metadata, and
`llama-server` reads it and does math with it. Each model's page lists the files it was built from, under
"Built from".

## Quality and speed settings for each model

`--where` says where the model runs (`cpu`, `gpu`, `hybrid`). `--profile` sets quality against speed.
`--profile exact` gives the model's own output, unchanged; the other profiles give up a little of that for
speed. How much differs per model: see the model's page. The usage guide explains every profile under
[Pick a profile](../usage.md#pick-a-profile).

## Other models on Hugging Face

Five more research variants (Lemon, Lime, Yuzu, Pomelo, Citron) are kept for transparency. They are not
recommended for production. They are under [huggingface.co/aidevgen](https://huggingface.co/aidevgen).

## Limits we know of

- Kiwi and Ternberry have lower quality, and Kiwi is experimental.
- Our speed measurements come from one PC. See [Measured speed](../../README.md#highlights), and run
  `aidevgen --benchmark` on your own PC.
- In the preview packages, some card libraries (Metal, SYCL, OpenCL, OpenVINO) cannot compute the weight
  format of some models on the card. Then the processor does the work, and aidevgen says so.

## Tell us what happened

Use the [issue forms](https://github.com/aiddevgen-dev/aidevgen-engine/issues/new/choose). A report is
welcome also when it simply works: choose "It runs on my PC" and say which model and profile you use.

Want this set up on your own hardware, or built into your product? aidevgen builds private AI and on-premise AI deployments: [get in touch](https://aidevgen.org/getintouch/).
