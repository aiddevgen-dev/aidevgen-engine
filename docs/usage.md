# Using the aidevgen engine

A guide to running Qwen4-35B-A3B locally. Every speed number in this guide was measured on the
**Windows** build, on one machine: a Ryzen 9 5900X, 64 GB RAM, and an RTX 3060 12 GB; other Windows hardware
is expected to work but was not measured. **The Linux build has no speed measurements yet** — it
has only been functionally tested by running it in a clean Ubuntu 22.04 container, not benchmarked.

**Which version do I have?** Run `aidevgen.exe --version` (or `llama-server.exe --version`).
This guide describes the **current release, v1.2.3prod**. Anywhere it says "as of v1.2.2" or
"requires v1.2.2", that behavior does **not** exist on a build older than v1.2.2. If `--version`
doesn't print `aidevgen: 1.2.3` or newer, download the
[latest release](https://github.com/aiddevgen-dev/aidevgen-engine/releases/latest) to get it.
On **v1.2.2 or older** under Linux, the first model download fails on a standard Ubuntu with
`SSL server verification failed`; v1.2.3 fixes it.
Still on **v1.2.1**: it works, but a startup crash in it was fixed in v1.2.2 (see that
release's own notes for the one-line workaround if you can't upgrade right away), and it does not
have the automatic speed defaults, model-choice menu, or Ternberry support added in v1.2.2.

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
- **Linux:** `tar -xzf aidevgen-linux-x64.tar.gz` creates an `aidevgen` folder — `cd aidevgen`,
  then `./aidevgen`. From a file manager instead: open the extracted folder (Extract also creates
  it there), right-click an empty area and choose "Open in Terminal", then type `./aidevgen` and
  press Enter. Double-clicking the file may also work on some desktop environments (it opens its
  own terminal window if started without one), but not every desktop supports this, so the
  terminal steps above are the reliable way to start it. If double-clicking does nothing and
  you'd rather not use a terminal, right-click the file, open Properties, and allow it to run as a
  program, then try again.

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
| No suitable GPU, 16-26 GB system RAM | Kiwi in low-memory mode (CPU, slow; much slower from a hard disk) | ~21 GB RAM |
| Less than 16 GB system RAM | — | aidevgen reports it needs at least 16 GB of RAM |

The model downloads once — about 34 GB for Mango, about 31 GB for Cherry, or about 21 GB for
Kiwi — into llama.cpp's shared model cache on your computer. Every later launch reuses it. Make
sure you have at least 40 GB of free disk space before the first run, whichever model aidevgen
picks. That cache is the standard Hugging Face cache, not this download's own folder:
`%USERPROFILE%\.cache\huggingface\hub` on Windows, `~/.cache/huggingface/hub` on Linux (unless
`LLAMA_CACHE` or `HF_HOME` is set). Deleting the aidevgen folder does **not** delete the
downloaded model — delete the model's own folder in that cache instead to free the space.

If your graphics card can't run the model, aidevgen switches to the processor automatically; the
Mango model it then uses is a separate download of about 34 GB (Kiwi, about 21 GB, on PCs with
less RAM).

Make sure you have room for that second download.

If something goes wrong:

| Message | Meaning | What to do |
|---|---|---|
| Not enough memory | Your computer doesn't have enough RAM/VRAM for any model aidevgen can run (message names how much you have) | Free up memory, close other programs, or use a machine with more RAM |
| The model didn't fit in this PC's free memory | Enough memory is installed overall, but not enough was free right now (often other programs using it) | Close other programs, or restart your computer, then open aidevgen again |
| No internet connection / the download failed | The first-run model download was interrupted | Check your connection and relaunch aidevgen — it resumes the download instead of starting over |
| Another program is using the ports or the model | Something else has port 8080-8089 or the model file open | Close other AI programs and relaunch |

See `README-FIRST.txt`, included in the download, for the same information in one place.

## 2. The fastest way to run `llama-server` yourself

Everything below is optional — for running a specific configuration or scripting something
yourself; the launcher above already applies the same settings automatically. These are the
**recommended commands**: one per device, built from the settings behind the speed figures on
this page, with only the `-hf` repo name (and `-t`, set for your processor) changing between
models. Leaving out the speculative-decoding or `AIDEV_*` lines costs real speed — see the
mistakes table near the end of this section.

**Device note:** this one download bundles both GPU backends — `ggml-cuda` (NVIDIA) and
`ggml-vulkan` (everything else with a Vulkan driver) — alongside every CPU variant, in the same
folder. When you run `llama-server` yourself, say which backend to use with `-dev CUDA0`,
`-dev Vulkan0`, or `-dev none` (CPU only); the launcher picks this automatically, but a manual
command needs it spelled out.

Run both commands below from inside the extracted aidevgen folder — the `draft_vocab_65536.txt`
file ships there. `-hf` downloads the model into the same shared Hugging Face cache the launcher
uses, so a model the launcher already downloaded is reused, not fetched twice.

### CPU: the production setup, about 22 tok/s on a Ryzen 9 5900X (Windows)

The flags are identical on both operating systems; the ~22 tok/s figure is from the Windows build
(see the note at the top of this page — Linux has no speed measurements yet).

**As of aidevgen engine v1.2.2, nothing below needs to be set by hand for this model.** The thirteen
`AIDEV_*` lines earlier versions of this guide showed here are no longer required — see
[AIDEV_* defaults for qwen4exp models](#aidev_-defaults-for-qwen4exp-models-v122) below for why.
Setting any of them yourself still works and still overrides the default.

Windows — save as `run-cpu.bat` in the aidevgen folder and double-click it:

```bat
cd /d "%~dp0"
"%~dp0llama-server.exe" -hf aidevgen/Mango-Qwen4-35B-A3B-GGUF -dev none ^
  -ngl 0 -ot "per_layer_token_embd.weight=CPU" -lm none --lazy-mode off -nr ^
  -c 8192 -np 1 --jinja -t 8 ^
  --port 8080 --host 127.0.0.1 --cors-origins localhost ^
  --spec-type draft-mtp --spec-draft-n-min 0 --spec-draft-n-max 1 --spec-draft-p-min 0 ^
  --spec-draft-vocab draft_vocab_65536.txt
pause
```

The launcher opens the chat at the address it shows in the window (or open `http://127.0.0.1:8080` in your browser).

Linux — save as `run-cpu.sh` in the aidevgen folder, `chmod +x run-cpu.sh`, then run it:

```sh
cd "$(dirname "$0")"
./llama-server -hf aidevgen/Mango-Qwen4-35B-A3B-GGUF -dev none \
  -ngl 0 -ot "per_layer_token_embd.weight=CPU" -lm none --lazy-mode off -nr \
  -c 8192 -np 1 --jinja -t 8 \
  --port 8080 --host 127.0.0.1 --cors-origins localhost \
  --spec-type draft-mtp --spec-draft-n-min 0 --spec-draft-n-max 1 --spec-draft-p-min 0 \
  --spec-draft-vocab draft_vocab_65536.txt
```

#### AIDEV_* defaults for qwen4exp models (v1.2.2+)

As of aidevgen engine v1.2.2, the engine checks the loaded GGUF's own `general.architecture` field
at load time. When it reads `qwen4exp` — the architecture every model aidevgen ships itself uses
(Mango, Cherry, Kiwi, Durian, Ternberry) — it turns the thirteen `AIDEV_*` flags described under
[Settings that matter](#settings-that-matter) below on by itself, with no `set`/`export` line
needed. If you set any of them yourself first (`0` or `1`), your value always wins over the
automatic default — this feature only changes what happens when a flag is left unset. Loading any
other GGUF (a different architecture), or loading a `qwen4exp` file on an aidevgen build older than
v1.2.2, behaves exactly as before: nothing is set automatically, and each flag needs its own
`set`/`export` line to turn on. Confirm your build has this behavior with `aidevgen.exe --version`
(or `llama-server.exe --version`) — look for `aidevgen: 1.2.2` or newer. Measured one-click gain,
v1.2.1 → v1.2.2, same launcher argv on both sides, short paired run (2 alternating cycles) on the
Ryzen 9 5900X reference machine (this figure is the combined effect of every v1.2.2 default
together — the AIDEV_* auto-on above, `--dld-profile balanced`, and `--mtp-override` — not this
one default in isolation): Mango, CPU, 12 threads, 24.4 → 28.6 tok/s (+16.9%); Cherry, RTX 3060
12 GB, 73.1 → 77.8 tok/s (+6.5%). See RELEASE_NOTES for the full table.

Use the same two commands for any other CPU variant — just change the `-hf` repo name:

| Variant | `-hf` repo |
|---|---|
| Mango (standard, recommended default) | `aidevgen/Mango-Qwen4-35B-A3B-GGUF` |
| Durian (uncensored) | `aidevgen/Durian-Qwen4-35B-A3B-Uncensored-GGUF` |
| Kiwi (1-bit, for low-RAM machines) | `aidevgen/Kiwi-Qwen4-35B-A3B-1bit-GGUF` |
| Lemon, Lime, Yuzu, Pomelo, Citron (research variants, not recommended for production) | `aidevgen/Lemon-Qwen4-35B-A3B-GGUF`, `aidevgen/Lime-Qwen4-35B-A3B-GGUF`, `aidevgen/Yuzu-Qwen4-35B-A3B-GGUF`, `aidevgen/Pomelo-Qwen4-35B-A3B-GGUF`, `aidevgen/Citron-Qwen4-35B-A3B-GGUF` |

On PCs with less than about 40 GB of RAM, add `--cache-ram 0` (the default 8 GB prompt cache competes with the model for RAM).

### NVIDIA GPU: the "max-speed" setup

Same flags on both operating systems; the tok/s figures below are from the **Windows** build. The
Linux build has no speed measurements yet — only functional testing in a clean Ubuntu 22.04
container.

Windows — save this as a `.bat` file in the aidevgen folder and double-click it:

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

On the reference RTX 3060, on Windows, the Mango model ran at 84 tok/s with these v1.2.3
settings and the optional drafter file, against 66 tok/s with v1.2.2 and its settings. The Cherry model was not measured
again for v1.2.3 (v1.2.2 ran it at about 59 tok/s with the older settings).

- `--moe-cache-mib 7056` suits a 12 GB card. Use your free video memory in MiB minus 4000. If that
  is below 1500, add `--moe-cache-cpu-share 0.25` and use `-t 6 -tb 6`.
- `-t 1` is on purpose: the card does the work, and more threads only wait for it.
- The `-ot` line must come before `-cmoe`. With a second card, use its name in place of `CUDA0`.

No `AIDEV_*` environment variables are needed for this GPU profile.

### AMD or Intel GPU (Vulkan)

The NVIDIA settings above are for CUDA only. For Vulkan, use this command. Save it as a
`.bat` file in the aidevgen folder and double-click it:

```bat
cd /d "%~dp0"
"%~dp0llama-server.exe" -hf aidevgen/Cherry-Qwen4-35B-A3B-GPU-GGUF -dev Vulkan0 ^
  -ngl 99 -ot "per_layer_token_embd.weight=CPU" -lm none --lazy-mode off -nr --jinja -np 1 ^
  -c 8192 -t 12 -fa on -ub 1024 ^
  --port 8080 --host 127.0.0.1 --cors-origins localhost ^
  -cmoe --moe-cache-mib 7488 --moe-cache-cpu-share 0 ^
  --spec-type draft-mtp,ngram-mod --spec-draft-n-max 2 --spec-draft-p-min 0 --spec-draft-n-ubatch 32
pause
```

(Linux: `./llama-server` with the same flags, as in the NVIDIA example above. Same caveat as
elsewhere in this section: the numbers below are from the **Windows** build; Linux has no speed
measurements yet, only functional testing in a clean Ubuntu 22.04 container.)

On the reference RTX 3060 through Vulkan, on Windows, this ran the Cherry model at about 40 tok/s,
against about 59 tok/s for the CUDA path on the same test. Quality matched: KL divergence vs the
original model 0.087 (89.6% same top token), against 0.086 (89.5%) for CUDA. Output is not
byte-identical to CUDA (different GPU kernels round differently). Lower `--moe-cache-mib` on cards
with less memory.
AMD and Intel GPUs were not measured.

**Note:** the automatic speed defaults described above are keyed only on
`general.architecture = qwen4exp`, not on CPU or GPU, so they also set `AIDEV_SPEC_GATE=1` on a GPU
run of these models unless you set it yourself. Whether that helps or hurts on a GPU has not been
separately measured. If you see a GPU speed or quality problem, try `set AIDEV_SPEC_GATE=0`
(or `export AIDEV_SPEC_GATE=0`) before launching to rule it out.

### Settings that matter

- `-t` on CPU: set it to your processor's number of **physical** cores (not threads/logical
  processors); on the 12-core reference CPU, 8 was fastest, so try a value at or a little below your
  core count. The NVIDIA command uses `-t 1` on purpose (see above).
- `--spec-type draft-mtp ...` (plus `--spec-draft-vocab draft_vocab_65536.txt` on CPU): speculative
  decoding with the model's built-in draft head — most of the speed comes from this. Never leave
  it out.
- The thirteen `AIDEV_*` lines (CPU only): the verified CPU speed stack (+13.86% on the reference
  machine from the original ten, plus 3 more added since that add roughly +28-30% long-prompt
  processing speed, bit-identical) — identical output either way. **As of v1.2.2, these default to
  on automatically whenever the loaded GGUF's `general.architecture` is `qwen4exp`** (aidevgen's own
  Mango/Cherry/Kiwi/Durian/Ternberry models) — see
  [AIDEV_* defaults for qwen4exp models](#aidev_-defaults-for-qwen4exp-models-v122) above. Setting
  any of them to `0` or `1` yourself always overrides the default, on any architecture. On a
  non-`qwen4exp` GGUF, or on a build older than v1.2.2, nothing is automatic — set them by hand as
  shown in earlier versions of this guide, or that part simply runs the plain code path.
- `--dld-profile NAME` and `--mtp-override FILE` (measured on Durian, Mango, Cherry, and Kiwi — see
  each model's own card for its numbers): a single flag to pick a speed/quality recipe, and a flag
  to swap in an updated speculative-decoding drafter head. `--mtp-override` is lossless on every
  model by construction (speculative decoding's own verification guarantees identical final output
  regardless of drafter quality). `--dld-profile`'s 8 recipes are **not all the same kind of
  change**: `exact` is lossless everywhere; `high`/`balanced` carry a real, measured (KL-checked)
  quality cost that differs per model — check the specific model's card, don't assume one model's
  number applies to another; `fast`/`faster`/`turbo`/`turbo_plus` are research-only (real speed, no
  accuracy check at all); `extra_fast` is known broken (loops) on every model, a generic engine bug.
  Both flags are aidevgen-engine-only; other engines ignore `--dld-profile`/`--mtp-override`
  entirely (they won't even recognize the flags) and plain-ignore the `AIDEV_*` lines.
- `-dev none` on CPU: the download bundles GPU backends too; this keeps all work on the processor.
  On GPU use `-dev CUDA0` or `-dev Vulkan0`.
- `-cmoe --moe-cache-mib N --moe-cache-cpu-share 0` (GPU): routed experts stay in system RAM, the
  most-used ones are cached on the card. On NVIDIA, N is your free video memory in MiB minus
  4000: 7056 on a 12 GB card (measured). Through Vulkan, the measured value is 7488 on the same
  card. On cards with more video memory a larger N should help; this project has not tested it.
- `-ot per_layer_token_embd.weight=CPU -lm none --lazy-mode off -nr -np 1 -c 8192 --jinja` (and on
  GPU `-ngl 99 -fa on -ub 1024`, and on NVIDIA `-tb 8 --poll 0 --dld-profile exact` with the
  `-ot "blk\.40..."` line): part of the measured setup, so keep them exactly as shown.

### Mistakes that cost speed

| Mistake | What happens | Fix |
|---|---|---|
| Using upstream llama.cpp, or another llama.cpp build, instead of this download's `llama-server` | No `AIDEV_*` kernels and no draft-vocab support → slower | Run the `llama-server` that ships inside this download |
| Leaving out the `--spec-*` lines | No speculative decoding → the biggest single loss | Always include the `--spec-type draft-mtp ...` line for your device |
| CPU without the thirteen `AIDEV_*` lines, on a non-`qwen4exp` model or an aidevgen build older than v1.2.2 | Slower (the original ten measured +13.86% combined; the 3 added since add roughly +28-30% more on long prompts) | On `qwen4exp` models (Mango/Cherry/Kiwi/Durian/Ternberry) with v1.2.2+, this is automatic — nothing to do. Otherwise, set all thirteen `AIDEV_*` variables before launching |
| On CPU, `-t` set to the number of threads instead of physical cores | Slower — threads share each core | Use your processor's physical core count, or a little below it |
| Forgetting `-dev none` on CPU with this download | GPU backends can take part of the work | Always pass `-dev none` for a CPU-only run |
| GPU without `-cmoe` and a cache size | The model doesn't fit / spills | Add `-cmoe --moe-cache-mib N --moe-cache-cpu-share 0` |
| A cache that leaves less than about 4000 MiB of video memory free | Out-of-memory errors | Lower `--moe-cache-mib` |
| Other programs using the graphics card, or heavy programs running | Slower, and on GPU less room for the cache | Close them before starting |
| A laptop on battery / power-saving mode | Slower | Plug in and use best-performance power mode |
| RAM running at its slow default speed, or as a single stick | CPU speed is limited by memory speed | Check Task Manager → Performance → Memory "Speed" and "Slots used"; enable XMP/EXPO in the BIOS |
| Two servers running at once | Slower | Run one copy at a time |

### Low-memory PCs (16-26 GB)

If your PC has 16-26 GB of system RAM, the launcher picks Kiwi (the smaller, lower-quality model) and runs in a special low-memory mode automatically. Replies will be slow, and much slower if the model is on a hard disk instead of an SSD. The default 8 GB prompt cache competes with the model for RAM, so `--cache-ram 0` disables it.

As of v1.2.2, this low-memory command also gets the thirteen `AIDEV_*` speed-stack flags
automatically (the same `qwen4exp`-architecture check described above) — previously this exact
command never set them by hand, so this is a free addition here, not something that needs any
change to the command below. The speed effect has not been separately measured in this specific
low-RAM configuration (RAM-tier eviction dominates at this memory size); the +13.86%/+28-30%
figures above are from the full-RAM reference machine, not this case.

This is the equivalent hand-run command:

Windows:

```bat
cd /d "%~dp0"
set AIDEV_RAM_TIER=auto
set AIDEV_EXPERT_PREFETCH=1
"%~dp0llama-server.exe" -hf aidevgen/Kiwi-Qwen4-35B-A3B-1bit-GGUF -dev none ^
  -lm mmap --lazy-mode off -nr -c 8192 -np 1 --jinja -t 8 ^
  --ctx-checkpoints 1 --cache-ram 0 ^
  --port 8080 --host 127.0.0.1 --cors-origins localhost
pause
```

Linux:

```sh
cd "$(dirname "$0")"
export AIDEV_RAM_TIER=auto AIDEV_EXPERT_PREFETCH=1
./llama-server -hf aidevgen/Kiwi-Qwen4-35B-A3B-1bit-GGUF -dev none \
  -lm mmap --lazy-mode off -nr -c 8192 -np 1 --jinja -t 8 \
  --ctx-checkpoints 1 --cache-ram 0 \
  --port 8080 --host 127.0.0.1 --cors-origins localhost
```

**Not yet using `--mtp-override` or speculative decoding here, on purpose.** Both are safe and
recommended on the main Kiwi command (see its own model card), but their RAM impact specifically
*inside* this already-tightest low-memory budget (16-26 GB total) hasn't been verified yet — don't
add them to this exact command until that's checked. This is a real open gap, not an oversight.

### Low-core-count PCs (4-6 cores, Intel or AMD/Ryzen)

Everything above was measured on a 12-core Ryzen 9 5900X. Lower core counts work the same way —
same flags, same engine — but will be slower, and **the exact number on your specific CPU hasn't
been measured by this project** unless noted otherwise below. Two things matter more on a
low-core-count PC than on the reference machine:

- **`-t` must match your processor's *physical* core count, not its thread count.** On a 4-core
  CPU without hyperthreading, that's `-t 4`; on a 4-core CPU *with* hyperthreading/SMT (8 logical
  threads), it's still `-t 4`, not `-t 8` — the same "physical cores, not threads" rule as the
  5900X, just with a smaller number. Try values at or a little below your physical core count if
  the default doesn't feel right.
- **Memory bandwidth, not core count, is usually the real limit on a low-core CPU.** If your RAM
  is running below its rated speed, or you have only one memory stick installed, enabling XMP
  (Intel) or EXPO (AMD) in the BIOS, or adding a matching second stick, can help more than any
  flag — the launcher's own memory-speed hint (added in v1.2.0) checks for this automatically.

**Real tester reports on lower-core-count hardware** (not this project's own machine — included
because they're the closest real data point for 4-6 core PCs):
- **Intel i7-11700K (8C/16T, AVX-512, 64 GB RAM, RTX 3090), 2026-12-17**: Cherry on GPU ~75 tok/s;
  Durian on CPU with the full speed stack ~14.6 tok/s at `-t 8` (12.6 tok/s at `-t 16` — confirms
  the physical-core rule holds here too). The gap versus the 5900X's ~22 tok/s is attributed to
  memory bandwidth (this PC's RAM was running at its un-boosted default speed, XMP off), not core
  count — modeled, not separately re-measured, at ~29 GB/s effective bandwidth vs. the 5900X's
  ~45 GB/s.
- **Intel i5-7500T (4C/4T, 16 GB RAM, integrated graphics), 2026-12-17**: the closest real 4-core
  data point. The one-click launcher correctly refuses below its 26 GB minimum RAM threshold (this
  PC has 16 GB) and the integrated GPU is correctly ignored (no discrete-GPU fallback exists for
  it). Hand-run with Durian: **1.3-3.6 tok/s plain**, improving to **2.1 tok/s** with
  `AIDEV_RAM_TIER=auto AIDEV_EXPERT_PREFETCH=1` set (the low-memory flags from the section above —
  the RAM budget hit this engine's 256 MiB floor on this specific PC, so the improvement is modest).
  **This was before `--dld-profile`/`--mtp-override` existed** — not yet re-tested with either flag
  on 4-core hardware.
- **No Ryzen-specific low-core-count report exists.** The physical-core thread rule and the
  memory-bandwidth point above are architecture-agnostic and should hold on a 4-6 core Ryzen too,
  but there is no real measurement to back a specific tok/s number — treat any Ryzen 4-6 core
  estimate as unmeasured until a real report comes in.

**Honest expectation-setting for a 4-core PC**: based on the two real reports above, expect
**noticeably slower than the 5900X's numbers** — the i5-7500T's 1.3-3.6 tok/s (pre-v1.2.1, 16 GB
RAM, no discrete GPU) is the realistic low end; a 4-core PC with more RAM and a fast GPU would do
much better via Cherry on GPU, where core count barely matters at all (GPU inference is not
CPU-core-bound the way CPU inference is).

### For testers

To benchmark your machine's performance, run `aidevgen --benchmark`. Results are written to `aidevgen-benchmark.txt` next to `aidevgen-log.txt`. Send that file with any performance report.

**Thread count:** use `--threads N` to override the default thread count (the launcher picks physical core count automatically).

**Low-memory testing:** use `--force cpu-lowram` to force the low-memory configuration regardless of available RAM.

**AVX2 vs AVX-512:** on a CPU with AVX-512, the launcher picks the highest-tier AVX-512 variant
automatically. To compare it against the plain AVX2 path:

1. Run `aidevgen --benchmark` once normally.
2. Temporarily move these seven CPU variant files out of the aidevgen folder (all AVX-512
   variants) — Windows: `ggml-cpu-icelake.dll`, `ggml-cpu-cascadelake.dll`,
   `ggml-cpu-cannonlake.dll`, `ggml-cpu-skylakex.dll`, `ggml-cpu-cooperlake.dll`,
   `ggml-cpu-zen4.dll`, `ggml-cpu-sapphirerapids.dll`; Linux: the same names with
   `libggml-cpu-*.so` instead of `ggml-cpu-*.dll`.
3. Run `aidevgen --benchmark` again — the launcher falls back to the `haswell` variant, the AVX2
   baseline.
4. Check the startup log shows "SSE3 SSSE3 AVX AVX2 F16C FMA ..." with no AVX512 flags; if it
   still shows AVX512, the test didn't take effect.
5. Restore the seven files.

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
| `llama-server --version` shows a number like `1.1.0-dev` | That's llama.cpp's own internal version scheme, unrelated to this project's release number | Check the SHA256 of your downloaded file against `SHA256SUMS.txt` on the [release page](https://github.com/aiddevgen-dev/aidevgen-engine/releases) to confirm which aidevgen release you have |
| Batch file fails with `'llama-server.exe' is not recognized` | Some systems set `NoDefaultCurrentDirectoryInExePath`, which stops Windows from finding a program in the current folder by name alone | The commands on this page call `"%~dp0llama-server.exe"` (the full path to the folder the script is in) for exactly this reason — make sure you're using the current command, not an older copy |
| Startup warning: "no API key is set and CORS allows all origins" | Normal upstream `llama-server` behavior when no `--api-key` is set; harmless with `--host 127.0.0.1` (not reachable from the network), but a malicious page open in the same browser could still read responses over CORS | The commands on this page already add `--cors-origins localhost`, which closes this; add `--api-key` yourself for extra protection if you want it |

The startup log prints which CPU variant loaded (`CPU backend loaded, features: ...`), which is
the first thing to check when speed is lower than expected.

## 5. Building from source

See [build-portable.md](build-portable.md) for the exact options behind the release builds, or use
a plain `cmake -B build -DGGML_NATIVE=ON` for the fastest build on your own machine.

---

Built by [aidevgen](https://aidevgen.org), a [local AI development company](https://aidevgen.org/local-ai/).
Need [private AI](https://aidevgen.org/private-ai/) or [on-premise AI](https://aidevgen.org/on-premise-ai/)
deployed on your own hardware? [Get in touch](https://aidevgen.org/getintouch/) · hello@aidevgen.org
