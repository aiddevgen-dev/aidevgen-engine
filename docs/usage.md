# Using the aidevgen engine

A guide to running Qwen4-35B-A3B locally. Every speed number in this guide was measured on the
**Windows** build, on one machine: a Ryzen 9 5900X and an RTX 3060 12 GB; other Windows hardware
is expected to work but was not measured. **The Linux build has no speed measurements yet** — it
has only been functionally tested by running it in a clean Ubuntu 22.04 container, not benchmarked.

## 1. Easiest way: download, double-click, chat

From the [latest release](https://github.com/aiddevgen-dev/aidevgen-engine/releases/latest),
download the one file for your operating system:

| Your OS | Download |
|---|---|
| Windows 10/11, 64-bit | `aidevgen-windows-x64.zip` |
| Linux, 64-bit, glibc 2.35+ (Ubuntu 22.04 or newer) | `aidevgen-linux-x64.tar.gz` |

Unzip it anywhere — there's nothing to install, and one download works for CPU, NVIDIA GPUs and
other Vulkan-capable GPUs alike.

Then:

- **Windows:** right-click the downloaded zip, choose "Extract All", then open the extracted
  folder and double-click `aidevgen.exe`. The first time, Windows will likely show a blue
  "Windows protected your PC" screen — that's normal for a new, not-yet-code-signed program, not a
  sign anything is wrong. Click "More info", then "Run anyway". On some Windows 11 PCs, a stricter
  setting called Smart App Control may block it completely instead, with no "Run anyway" option —
  that means this PC doesn't allow unsigned programs to run yet (see `README-FIRST.txt` for what
  that means and how to change it).
- **Linux:** open the extracted folder, right-click an empty area and choose "Open in Terminal",
  then type `./aidevgen` and press Enter. Double-clicking the file may also work on some desktop
  environments (it opens its own terminal window if started without one), but not every desktop
  supports this, so the terminal steps above are the reliable way to start it. If double-clicking
  does nothing and you'd rather not use a terminal, right-click the file, open Properties, and
  allow it to run as a program, then try again.

A window opens and stays open while you chat — closing it stops the AI. It shows, in order: one
line naming the hardware it found on your computer; download progress the first time only, while
it fetches the model your hardware needs (later launches reuse the saved copy); "Opening the chat
in your browser…", after which your browser opens on its own to the chat page at
`http://127.0.0.1:8080` (or the next free port up to 8089, if 8080 is already taken); a
tokens-per-second line after each reply; and any error message, described below. Details are also
written to `aidevgen-log.txt`, saved next to the launcher.

aidevgen picks the model for you based on your hardware:

| Your hardware | Model | Needs |
|---|---|---|
| NVIDIA GPU, 8 GB+ VRAM, 24 GB+ system RAM | [Cherry](https://huggingface.co/aidevgen/Cherry-Qwen4-35B-A3B-GPU-GGUF) (GPU) | ~8 GB VRAM + ~20 GB RAM |
| Other GPU (AMD/Intel) with 8 GB+ VRAM, via Vulkan, 24 GB+ system RAM | [Cherry](https://huggingface.co/aidevgen/Cherry-Qwen4-35B-A3B-GPU-GGUF) (GPU) | ~8 GB VRAM + ~20 GB RAM |
| No suitable GPU, 40 GB+ system RAM | [Mango](https://huggingface.co/aidevgen/Mango-Qwen4-35B-A3B-GGUF) (CPU) | ~36 GB RAM |
| No suitable GPU, 26-40 GB system RAM | [Kiwi](https://huggingface.co/aidevgen/Kiwi-Qwen4-35B-A3B-1bit-GGUF) (CPU, 1-bit, lower quality) | ~24 GB RAM |
| Less than 26 GB system RAM | — | aidevgen reports it needs at least 26 GB of RAM |

The model downloads once — about 34 GB for Mango, about 31 GB for Cherry, or about 21 GB for
Kiwi — into llama.cpp's shared model cache on your computer. Every later launch reuses it. Make
sure you have at least 40 GB of free disk space before the first run, whichever model aidevgen
picks. That cache is the standard Hugging Face cache, not this download's own folder:
`%USERPROFILE%\.cache\huggingface\hub` on Windows, `~/.cache/huggingface/hub` on Linux (unless
`LLAMA_CACHE` or `HF_HOME` is set). Deleting the aidevgen folder does **not** delete the
downloaded model — delete the model's own folder in that cache instead to free the space.

If your graphics card can't run the model, aidevgen switches to the processor model
automatically — that model is a separate download (up to about 34 GB more), so keep extra disk
space free in that case.

If something goes wrong:

| Message | Meaning | What to do |
|---|---|---|
| Not enough memory | Your computer doesn't have enough RAM/VRAM for any model aidevgen can run (message names how much you have) | Free up memory, close other programs, or use a machine with more RAM |
| The model didn't fit in this PC's free memory | Enough memory is installed overall, but not enough was free right now (often other programs using it) | Close other programs, or restart your computer, then open aidevgen again |
| No internet connection / the download failed | The first-run model download was interrupted | Check your connection and relaunch aidevgen — it resumes the download instead of starting over |
| Another program is using the ports or the model | Something else has port 8080-8089 or the model file open | Close other AI programs and relaunch |

See `README-FIRST.txt`, included in the download, for the same information in one place.

## 2. Advanced: run `llama-server` yourself

Everything below is optional — for running a specific configuration or scripting something
yourself. The launcher above runs equivalent commands automatically; use this if you want direct
control over flags, or want to use a different GGUF model.

**Device note:** this one download bundles both GPU backends — `ggml-cuda` (NVIDIA) and
`ggml-vulkan` (everything else with a Vulkan driver) — alongside every CPU variant, in the same
folder. When you run `llama-server` yourself, say which backend to use with `-dev CUDA0`,
`-dev Vulkan0`, or `-dev none` (CPU only); the launcher picks this automatically, but a manual
command needs it spelled out.

**Launcher vs. advanced-command speed:** the launcher uses its own default flags, not the
hand-tuned commands below — the two numbers are not the same measurement. Both are from the same
Windows reference machine (Ryzen 9 5900X / RTX 3060 12 GB):

| Plan | Launcher defaults (warm, 3×~300 tok) | Advanced command below |
|---|---|---|
| Mango (CPU) | 18.4 tok/s *(pre-rebuild measurement — to be re-measured)* | ~22 tok/s |
| Kiwi (CPU) | 21.9 tok/s *(pre-rebuild measurement — to be re-measured)* | not separately profiled |
| Cherry (CUDA) | 45.5 tok/s *(pre-rebuild measurement — to be re-measured)* | 59-68 tok/s |
| Cherry (Vulkan) | 39.8 tok/s *(pre-rebuild measurement — to be re-measured)* | ~40 tok/s |

### CPU (Mango), the measured production setup, about 22 tok/s on a Ryzen 9 5900X (Windows)

The flags are identical on both operating systems; the ~22 tok/s figure is from the Windows build
(see the note at the top of this page — Linux has no speed measurements yet).

Windows — save as `run-mango.bat` next to the unzipped files and double-click it:

```bat
cd /d "%~dp0"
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
  -m "C:\path\to\Mango-Qwen4-35B-A3B-00001-of-00002.gguf" -dev none ^
  -ngl 0 -ot "per_layer_token_embd.weight=CPU" -lm none --lazy-mode off -nr ^
  -c 8192 -np 1 --jinja -t 8 ^
  --spec-type draft-mtp --spec-draft-n-min 0 --spec-draft-n-max 1 --spec-draft-p-min 0 ^
  --spec-draft-vocab draft_vocab_65536.txt
```

Linux — save as `run-mango.sh` next to the extracted files, `chmod +x run-mango.sh`, then run it:

```sh
cd "$(dirname "$0")"
export AIDEV_RANGEKERN=1
export AIDEV_HC_FAST=1
export AIDEV_FUSED_GATE=1
export AIDEV_GDN_STATE_DIRECT=1
export AIDEV_SKIP_EMPTY=1
export AIDEV_SMALLFOLDS=1
export AIDEV_QSAHOIST=1
export AIDEV_MASK_SKIP=1
export AIDEV_AUTO_TOPOLOGY=1
export AIDEV_SPEC_GATE=1

./llama-server \
  -m "/path/to/Mango-Qwen4-35B-A3B-00001-of-00002.gguf" -dev none \
  -ngl 0 -ot "per_layer_token_embd.weight=CPU" -lm none --lazy-mode off -nr \
  -c 8192 -np 1 --jinja -t 8 \
  --spec-type draft-mtp --spec-draft-n-min 0 --spec-draft-n-max 1 --spec-draft-p-min 0 \
  --spec-draft-vocab draft_vocab_65536.txt
```

- `-t 8` was fastest on a 12-core CPU; try values around your physical core count.
- The ten `AIDEV_*` lines are the verified speed stack (+13.86% over the same engine without them,
  identical output). Leave any of them out and the engine simply runs the plain code path.
- `draft_vocab_65536.txt` ships in the download and enables speculative decoding, where most of
  the speed comes from.

### NVIDIA GPU (Cherry), the measured "max-speed" setup, 59-68 tok/s on an RTX 3060 (Windows)

Same flags on both operating systems; the tok/s figures are from the Windows build — Linux has no
speed measurements yet, only functional testing in a clean Ubuntu 22.04 container.

Windows — save this as a `.bat` file in the aidevgen folder and double-click it:

```bat
cd /d "%~dp0"
llama-server.exe ^
  -m "C:\path\to\Cherry-Qwen4-35B-A3B-00001-of-00002.gguf" -dev CUDA0 ^
  -ngl 99 -ot "per_layer_token_embd.weight=CPU" -lm none --lazy-mode off -nr --jinja -np 1 ^
  -c 8192 -t 12 -fa on -ub 1024 ^
  -cmoe --moe-cache-mib 7488 --moe-cache-cpu-share 0 ^
  --spec-type draft-mtp,ngram-mod --spec-draft-n-max 2 --spec-draft-p-min 0 --spec-draft-n-ubatch 32
```

Linux:

```sh
cd "$(dirname "$0")"
./llama-server \
  -m "/path/to/Cherry-Qwen4-35B-A3B-00001-of-00002.gguf" -dev CUDA0 \
  -ngl 99 -ot "per_layer_token_embd.weight=CPU" -lm none --lazy-mode off -nr --jinja -np 1 \
  -c 8192 -t 12 -fa on -ub 1024 \
  -cmoe --moe-cache-mib 7488 --moe-cache-cpu-share 0 \
  --spec-type draft-mtp,ngram-mod --spec-draft-n-max 2 --spec-draft-p-min 0 --spec-draft-n-ubatch 32
```

- The routed experts stay in system RAM (`-cmoe`), and `--moe-cache-mib` keeps the most-used ones
  on the GPU. 7488 MiB suits a 12 GB card; use roughly 60% of your free VRAM.
- No `AIDEV_*` variables are needed on the GPU, and `AIDEV_SPEC_GATE` is not recommended there.

### AMD / Intel GPU (Vulkan)

Same commands as the NVIDIA ones above, with `-dev Vulkan0` instead of `-dev CUDA0`. On the
Windows build, on an RTX 3060 through Vulkan, it ran at about 40 tok/s with the same accuracy as
CUDA; AMD and Intel cards were not measured, and the Linux build has no speed measurements yet.

### Other GGUF models

The engine runs any GGUF that llama.cpp b12969 runs. Drop the `--spec-*` and `-ot` options for
models without Qwen4's draft head and n-gram table.

## 3. Talk to it

`llama-server` serves an OpenAI-compatible API on `http://127.0.0.1:8080` (or the next free port)
and a built-in chat page at the same address. Point the base URL there from non-browser
OpenAI-compatible clients (curl, SDKs); browser pages on other sites are blocked on purpose. From
the command line:

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d "{\"messages\":[{\"role\":\"user\",\"content\":\"Explain speculative decoding in two sentences.\"}]}"
```

For one-off prompts without a server, use `llama-cli` with the same model options and
`-p "your prompt"`.

## 4. If something goes wrong

| Message or symptom | Meaning | What to do |
|---|---|---|
| Launcher: not enough memory | Your computer doesn't have enough RAM/VRAM for any model aidevgen can run | See the table in section 1; free memory or use a machine with more RAM |
| Launcher: the model didn't fit in this PC's free memory | Enough memory is installed overall, but not enough was free right now | Close other programs, or restart, then relaunch |
| Launcher: no internet connection / download failed | The first-run model download was interrupted | Check your connection and relaunch — it resumes |
| Launcher: another program is using the ports or the model | Something else has port 8080-8089 or the model file open | Close other AI programs and relaunch |
| A CPU instruction-set guard refuses to start | No CPU code path could load; a `ggml-cpu-*` file is missing | Re-extract the download; every `ggml-cpu-*` file must sit next to the exe |
| A GPU compute-capability guard refuses to start | Your NVIDIA GPU is not covered by this build | Use `-dev Vulkan0` or `-dev none`, or build from source for your GPU |
| Out of memory on the GPU | The expert cache is too large for the card | Lower `--moe-cache-mib`; as a fallback use `-cmoe` without a cache |
| Slow on CPU | Too many or too few threads, or the speed stack is off | Set `-t` to your physical core count and use the script above |
| Garbled text with repacked expert weights | `AIDEV_REPACK_IQ` is experimental and off by default | Leave it off |

The startup log prints which CPU variant loaded (`CPU backend loaded, features: ...`), which is
the first thing to check when speed is lower than expected.

## 5. Building from source

See [build-portable.md](build-portable.md) for the exact options behind the release builds, or use
a plain `cmake -B build -DGGML_NATIVE=ON` for the fastest build on your own machine.

---

Built by [aidevgen](https://aidevgen.org), a [local AI development company](https://aidevgen.org/local-ai/).
Need [private AI](https://aidevgen.org/private-ai/) or [on-premise AI](https://aidevgen.org/on-premise-ai/)
deployed on your own hardware? [Get in touch](https://aidevgen.org/getintouch/) · hello@aidevgen.org
