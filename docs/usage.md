# Using the aidevgen engine

A step-by-step guide to running Qwen4-35B-A3B locally with the prebuilt Windows builds. Everything
here was tested on a Ryzen 9 5900X and an RTX 3060 12 GB; other hardware is expected to work but was
not measured.

## 1. Pick a download

From the [Releases](https://github.com/aiddevgen-dev/aidevgen-engine/releases) page:

| Your hardware | Download | Model to use |
|---|---|---|
| Any 64-bit PC, no suitable GPU | `aidevgen-engine-win-x64-cpu.zip` | [Mango](https://huggingface.co/aidevgen/Mango-Qwen4-35B-A3B-GGUF) (needs ~36 GB RAM) or [Kiwi](https://huggingface.co/aidevgen/Kiwi-Qwen4-35B-A3B-1bit-GGUF) (~24 GB RAM, lower quality) |
| NVIDIA GPU, GTX 10-series to RTX 50-series | `aidevgen-engine-win-x64-cuda12.9.zip` | [Cherry](https://huggingface.co/aidevgen/Cherry-Qwen4-35B-A3B-GPU-GGUF) (8 GB+ VRAM with the expert cache sized to fit) |
| AMD or Intel GPU | `aidevgen-engine-win-x64-vulkan.zip` | Cherry |

Unzip anywhere. Each zip is self-contained; nothing needs installing. The NVIDIA zip needs a recent
NVIDIA driver (one that supports CUDA 12.x).

## 2. Get a model

Each model is two files that must sit in the same folder. Download both parts from the model page on
Hugging Face (for example https://huggingface.co/aidevgen/Mango-Qwen4-35B-A3B-GGUF) and pass part 1
with `-m`. The v1.0.0 zips have no HTTPS support, so the `-hf` auto-download option does not work with
them (v1.1.0 adds it). The second part
(11.5 GB) is the same file for every aidevgen model and for Unsloth's Qwen4 GGUFs; if you already
have it, copy it next to part 1 under the matching name instead of downloading it again.

## 3. Run it

### CPU (Mango), the measured production setup, about 22 tok/s on a Ryzen 9 5900X

Save this as `run-mango.bat` next to the unzipped files and double-click it:

```bat
set AIDEV_RANGEKERN=1
set AIDEV_HC_FAST=1
set AIDEV_FUSED_GATE=1
set AIDEV_GDN_STATE_DIRECT=1
set AIDEV_SKIP_EMPTY=1
set AIDEV_SMALLFOLDS=1
set AIDEV_QSAHOIST=1
set AIDEV_MASK_SKIP=1
set AIDEV_AUTO_TOPOLOGY=1
set AIDEV_SPEC_GATE=1

llama-server.exe ^
  -m "C:\models\Mango-Qwen4-35B-A3B-00001-of-00002.gguf" ^
  -ngl 0 -ot "per_layer_token_embd.weight=CPU" -lm none --lazy-mode off -nr ^
  -c 8192 -np 1 --jinja -t 8 ^
  --spec-type draft-mtp --spec-draft-n-min 0 --spec-draft-n-max 1 --spec-draft-p-min 0 ^
  --spec-draft-vocab draft_vocab_65536.txt
```

- `-t 8` was fastest on a 12-core CPU; try values around your physical core count.
- The ten `AIDEV_*` lines are the verified speed stack (+13.86% over the same engine without them,
  identical output). Leave any of them out and the engine simply runs the plain code path.
- `draft_vocab_65536.txt` ships in the zip and enables speculative decoding, where most of the speed
  comes from.

### NVIDIA GPU (Cherry), the measured "max-speed" setup, 59-68 tok/s on an RTX 3060

```bat
llama-server.exe ^
  -m "C:\models\Cherry-Qwen4-35B-A3B-00001-of-00002.gguf" ^
  -ngl 99 -ot "per_layer_token_embd.weight=CPU" -lm none --lazy-mode off -nr --jinja -np 1 ^
  -c 8192 -t 12 -fa on -ub 1024 ^
  -cmoe --moe-cache-mib 7488 --moe-cache-cpu-share 0 ^
  --spec-type draft-mtp,ngram-mod --spec-draft-n-max 2 --spec-draft-p-min 0 --spec-draft-n-ubatch 32
```

- The routed experts stay in system RAM (`-cmoe`), and `--moe-cache-mib` keeps the most-used ones on
  the GPU. 7488 MiB suits a 12 GB card; use roughly 60% of your free VRAM.
- No `AIDEV_*` variables are needed on the GPU, and `AIDEV_SPEC_GATE` is not recommended there.

### AMD / Intel GPU (Vulkan)

Same command as the NVIDIA one, from the Vulkan zip. On an RTX 3060 through Vulkan it ran at about
40 tok/s with the same accuracy as CUDA; AMD and Intel cards were not measured.

### Other GGUF models

The engine runs any GGUF that llama.cpp b12969 runs. Drop the `--spec-*` and `-ot` options for models
without Qwen4's draft head and n-gram table.

## 4. Talk to it

`llama-server` serves an OpenAI-compatible API on http://127.0.0.1:8080. The v1.0.0 zips do not include
the built-in chat page (opening the address in a browser returns 404; v1.1.0 adds the page), so use any
OpenAI-compatible chat client with its base URL set to `http://127.0.0.1:8080/v1`, or the command line:

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d "{\"messages\":[{\"role\":\"user\",\"content\":\"Explain speculative decoding in two sentences.\"}]}"
```

For one-off prompts without a server, use `llama-cli.exe` with the same model options and `-p "your prompt"`.

## 5. If something goes wrong

| Message or symptom | Meaning | What to do |
|---|---|---|
| `AIDEV_ISA_CHECK` refuses to start | No CPU code path could load; a `ggml-cpu-*.dll` is missing | Re-extract the zip; all `ggml-cpu-*.dll` files must sit next to the exe |
| `AIDEV_GPU_CC_CHECK` refuses to start | Your NVIDIA GPU is not covered by this build | Use the CPU or Vulkan zip, or build from source for your GPU |
| Out of memory on the GPU | The expert cache is too large for the card | Lower `--moe-cache-mib`; as a fallback use `-cmoe` without a cache |
| Slow on CPU | Too many or too few threads, or the speed stack is off | Set `-t` to your physical core count and use the `.bat` above |
| Garbled text with repacked expert weights | `AIDEV_REPACK_IQ` is experimental and off by default | Leave it off |

The startup log prints which CPU variant loaded (`CPU backend loaded, features: ...`), which is the
first thing to check when speed is lower than expected.

## 6. Building from source

See [build-portable.md](build-portable.md) for the exact options behind the release builds, or use a
plain `cmake -B build -DGGML_NATIVE=ON` for the fastest build on your own machine.

---

Built by [aidevgen](https://aidevgen.org), a [local AI development company](https://aidevgen.org/local-ai/).
Need [private AI](https://aidevgen.org/private-ai/) or [on-premise AI](https://aidevgen.org/on-premise-ai/)
deployed on your own hardware? [Get in touch](https://aidevgen.org/getintouch/) · hello@aidevgen.org
