![aidevgen](docs/assets/aidevgen-banner.png)

> 🚧 **Actively publishing.** aidevgen is rolling out its full engine and model lineup on GitHub and
> Hugging Face right now. The speed you see here comes directly from that engine work, and every
> optimization is checked against the original model before release, so output quality is preserved.
>
> **Please hold off on filing Issues** while we finish the initial publish — we aren't triaging them
> yet. Reach us at [hello@aidevgen.org](mailto:hello@aidevgen.org) or
> [aidevgen.org/getintouch](https://aidevgen.org/getintouch/).

# aidevgen engine

**Run Qwen4-35B-A3B locally with llama.cpp.** A llama.cpp fork for fast, verified local LLM
inference on consumer CPUs and GPUs, with prebuilt Windows binaries and ready-made GGUF models.

Built by [aidevgen](https://aidevgen.org), a [local AI development company](https://aidevgen.org/local-ai/) that delivers [private AI](https://aidevgen.org/private-ai/) and [on-premise AI](https://aidevgen.org/on-premise-ai/) deployments: [self-hosted LLMs](https://aidevgen.org/self-hosted-llm/) running on your own hardware, with nothing leaving your network.

**aidevgen engine** is a fork of [llama.cpp](https://github.com/ggml-org/llama.cpp) tuned to run
**Qwen4-35B-A3B** — a 35B-parameter, ~3B-active-parameter mixture-of-experts model — fast on
consumer CPUs and GPUs, and to work well with other GGUF models generally. Every optimization in
this fork is gated behind its own `AIDEV_*` flag, defaults to off (or to the exact behavior of
upstream llama.cpp), and — where it touches the math rather than just scheduling or memory — is
checked against the unflagged path for identical output before it ships. This repo is not
affiliated with `ggml-org` or `ggml.ai`.

## Highlights

These numbers are measured, not estimated, and are specific to the hardware listed. They are
copied from this project's own [aidevgen-findings](https://github.com/aiddevgen-dev/aidevgen-findings)
repository, where they were checked against the raw benchmark data behind them. **No numbers are
published for any other hardware** — if your CPU or GPU isn't listed, treat these as directional,
not a guarantee.

| Area | Result | Hardware |
|---|---|---|
| CPU decode speed, production config | **+13.86%** (19.26 → 21.92 tok/s) | Ryzen 9 5900X |
| CPU decode, 16 GB RAM cap | **3.874 → 8.363 tok/s** (2.16x) via the `ramfixes` RAM-tier work | Ryzen 9 5900X, RAM capped to 16 GB via a Windows Job Object |
| GPU correctness + speed fix (`moemultiaddfix`) | **+21.19%** on the isolated diagnostic config (43.28 → 52.45 tok/s) | RTX 3060 12 GB |
| GPU production profile (`max-speed`) | ~64.8–68.1 tok/s | RTX 3060 12 GB — reported as **not a confirmed gain**: the range overlaps the ~66.3 tok/s measured before these changes, so the diagnostic-config gain above is not shown at full-profile level |

See aidevgen-findings for the full methodology (alternating A/B cycles, judged-exactness checks,
what was tried and didn't work) behind every number above.

## What's different from llama.cpp

Every change here is an opt-in `AIDEV_*` environment variable. Unset or `0` means byte-for-byte
upstream behavior for every flag below unless the table says otherwise. "Changes output?" means
whether the flag can change the generated tokens, not just speed or memory.

### Production CPU flag stack

This is the specific combination measured in the "CPU decode speed, production config" result
above, on the dense Qwen4-35B-A3B GGUF:

| Flag | What it does | Default | Changes output? |
|---|---|---|---|
| `AIDEV_RANGEKERN` | AVX2 per-range quantized matmul kernel for Q4_K/Q5_K/Q6_K that mirrors the existing scalar `vec_dot` instruction-for-instruction | off | No |
| `AIDEV_HC_FAST` | Hoists the per-element index math in the hyper-connection combine ops to run once per contiguous run instead of once per element, with an AVX2 fast path and a fused sigmoid*scale variant | off | No |
| `AIDEV_FUSED_GATE` | Fuses the sigmoid-then-multiply output gate (Gated DeltaNet and QSA attention output) into a single graph node instead of two | off | No |
| `AIDEV_GDN_STATE_DIRECT` | Writes the Gated DeltaNet recurrent state straight into its cache cell instead of into a scratch tensor plus a separate copy node, only when that's provably safe for the node in question | off | No |
| `AIDEV_SKIP_EMPTY` | Skips dispatching the zero-element FILL/GET_ROWS/CPY ops that MTP replay's 0-row cache bookkeeping emits every step | off | No |
| `AIDEV_SMALLFOLDS` | Fuses a Gated DeltaNet RMS_NORM node and its trailing SCALE node into one fused op | off | No |
| `AIDEV_QSAHOIST` | Builds the QSA indexer's weight-scale/keep-mask constant tensor once per ubatch and reuses it across layers, instead of rebuilding it every layer | off | No |
| `AIDEV_MASK_SKIP` | Skips the dot-product work for attention spans a cheap prescan shows are fully masked out | off | No |
| `AIDEV_AUTO_TOPOLOGY` | Pins worker threads across the machine's real memory-link / last-level-cache / NUMA domains instead of a hardcoded mask. Placement only — never changes the thread *count* | off | No |
| `AIDEV_SPEC_GATE` (+ `AIDEV_SPEC_GATE_C`, `AIDEV_ADAPTIVE_PMIN`) | Confidence-gates which MTP/n-gram speculative drafts get offered to the target model at all | off | No on CPU (verified identical in the production test). **Not recommended on GPU:** there, a variant of this gate changed the output on 7 of 10 test prompts, and it was rejected for GPU use |

### Other `AIDEV_*` flags

| Flag | What it does | Default | Changes output? |
|---|---|---|---|
| `AIDEV_FUSED_MOE` | Fuses the MoE up and gate matmuls into one op with a single activation-quantize pass | off | No — gated off whenever an expert's row count could hit the tiled-GEMM threshold, the one case it would diverge |
| `AIDEV_MERGE_UP_GATE` | Merges each layer's separate up/gate expert tensors into one tensor at load time | off | No |
| `AIDEV_REPACK_IQ` / `AIDEV_REPACK_IQ_UNSAFE` | Experimental interleaved CPU repack kernels for IQ4_XS/IQ3_S expert weights | off | **Yes** — known to produce garbage output on the tested model; off by default, requires the explicit `_UNSAFE` override to force |
| `AIDEV_ROWSPLIT` | Alternate row-split scheduling for a gather-style kernel when there are fewer rows than threads | off | No |
| `AIDEV_EXPERT_CHUNK` | Alternate thread-to-chunk scheduling for expert matmuls, same chunk-plan formula as the existing fallback | off | No |
| `AIDEV_DELTANET_F16` | Stores the Gated DeltaNet recurrent state in F16 instead of F32, roughly halving its memory traffic | off | **Yes** — a lossy approximation; the state loses precision every token instead of only at rest |
| `AIDEV_IDXCACHE_MERGED` | Merges the hybrid index cache's key/value tensor layout for this model | off | No |
| `AIDEV_RAM_TIER` / `AIDEV_EXPERT_PREFETCH` | RAM-tiered MoE expert residency and prefetch for machines without enough RAM to hold every expert | off | No — only changes when/how pages are faulted in, never a computed value |
| `AIDEV_DROP_PAGES` | Drops page-cache residency for a tensor's pages right after they're read during model load | off | No |
| `AIDEV_HEAD_NOREPACK` | Forces the output head into a plain, host-readable CPU buffer even when weight repack is otherwise enabled | off | No |
| `AIDEV_ISA_CHECK` | Fail-closed check that the running CPU supports this build's compiled instruction sets; prints a clear message and exits instead of crashing with SIGILL | **on** | No (exits before generating anything if it fails) |
| `AIDEV_GPU_CC_CHECK` | Same fail-closed check, for GPU compute capability | **on** | No |
| `AIDEV_RESUME_DIR` / `AIDEV_RESUME_MAX_GB` | Directory and size cap for `llama-server`'s prompt-resume checkpoints | off | No |
| `AIDEV_SLOT_WATCHDOG_SEC` / `AIDEV_SLOT_WATCHDOG_INTERVAL_SEC` | Aborts a server slot that's been stuck past a configured number of seconds | off | No |
| `AIDEV_QUEUE_MAX_DEPTH` / `AIDEV_RATE_LIMIT_RPS` / `AIDEV_RATE_LIMIT_BURST` | Request-queue admission control for `llama-server` | off | No |
| `AIDEV_TOOL_CHECKPOINTS` | Tool-turn checkpointing for chat message spans | off | No |
| `AIDEV_THREAD_PROBE` | Alternate default thread-count heuristic used only when no explicit `-t` is given | off | Possibly — a different thread count can reorder floating-point summation |
| `AIDEV_LEDGER` | Node-dispatch census / coordinator diagnostic logging level | off | No |
| `AIDEV_OP_TIME` / `AIDEV_OP_TIME_EVERY_N` | Per-op timing table, dumped at exit and optionally on a periodic interval | off | No |
| `AIDEV_GDN_REPLAY_DEBUG` | Dumps Gated DeltaNet replay keep/discard counters at exit | off | No |

## Using it

The short version: download the zip for your hardware, get a model, run `llama-server`, and talk to it
through the OpenAI-compatible API on http://127.0.0.1:8080 from any OpenAI-compatible client
(v1.0.0 has no built-in chat page and no HTTPS auto-download; v1.1.0 adds both).

```bat
:: CPU, Mango (set the ten AIDEV_* speed flags first; see docs/usage.md for the ready-made .bat)
llama-server.exe -m Mango-Qwen4-35B-A3B-00001-of-00002.gguf -ngl 0 -ot "per_layer_token_embd.weight=CPU" ^
  -lm none --lazy-mode off -nr -c 8192 -np 1 --jinja -t 8 ^
  --spec-type draft-mtp --spec-draft-n-min 0 --spec-draft-n-max 1 --spec-draft-p-min 0 --spec-draft-vocab draft_vocab_65536.txt

:: NVIDIA GPU, Cherry (experts in RAM, 7.5 GB expert cache on a 12 GB card)
llama-server.exe -m Cherry-Qwen4-35B-A3B-00001-of-00002.gguf -ngl 99 -ot "per_layer_token_embd.weight=CPU" ^
  -lm none --lazy-mode off -nr --jinja -np 1 -c 8192 -t 12 -fa on -ub 1024 ^
  -cmoe --moe-cache-mib 7488 --moe-cache-cpu-share 0 ^
  --spec-type draft-mtp,ngram-mod --spec-draft-n-max 2 --spec-draft-p-min 0 --spec-draft-n-ubatch 32
```

**[docs/usage.md](docs/usage.md)** has the full guide: choosing a download, getting the model files,
the ready-made `.bat` files, the API, and what each error message means.

## Build

Standard CMake, same as upstream llama.cpp:

```bash
cmake -B build -DGGML_NATIVE=ON
cmake --build build --config Release -j
```

`-DGGML_NATIVE=ON` is fastest when you're building for the machine you'll run on — it compiles for
that CPU's exact instruction set. For a binary you'll copy to other machines, build portable
instead:

```bash
cmake -B build -DGGML_NATIVE=OFF -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON
cmake --build build --config Release -j
```

This builds every supported CPU instruction-set variant and picks the right one at runtime. Exact
options for the CPU, NVIDIA (CUDA) and Vulkan builds are in
[docs/build-portable.md](docs/build-portable.md).

## Download

Prebuilt **Windows x64** binaries are on the [Releases](https://github.com/aiddevgen-dev/aidevgen-engine/releases) page:

| Download | For | Notes |
|---|---|---|
| `aidevgen-engine-win-x64-cpu.zip` | Any x86-64 PC, CPU only | Picks the right CPU code path automatically (14 variants, from basic x86-64 up to AVX-512) |
| `aidevgen-engine-win-x64-cuda12.9.zip` | NVIDIA GTX 10-series through RTX 50-series | Includes the CUDA runtime; needs a recent NVIDIA driver |
| `aidevgen-engine-win-x64-vulkan.zip` | AMD, Intel or NVIDIA GPUs via Vulkan | Uses the GPU driver's Vulkan support |

Each zip has its own README with run commands, license texts and SHA-256 checksums. The builds were
verified on a Ryzen 9 5900X and an RTX 3060 12 GB; other hardware is expected to work but was not
measured.

## Models

GGUF weights on [huggingface.co/aidevgen](https://huggingface.co/aidevgen), all Qwen4-35B-A3B:

| Model | Use it for | Size |
|---|---|---|
| [**Mango**](https://huggingface.co/aidevgen/Mango-Qwen4-35B-A3B-GGUF) | CPU inference (recommended) | ~34 GB |
| [**Cherry**](https://huggingface.co/aidevgen/Cherry-Qwen4-35B-A3B-GPU-GGUF) | GPU max speed (recommended) | ~31 GB |
| [**Durian**](https://huggingface.co/aidevgen/Durian-Qwen4-35B-A3B-Uncensored-GGUF) | Uncensored CPU inference | ~27 GB |
| [**Kiwi**](https://huggingface.co/aidevgen/Kiwi-Qwen4-35B-A3B-1bit-GGUF) | Low-RAM machines (experimental, lower quality) | ~21 GB |

Five more research variants (Lemon, Lime, Yuzu, Pomelo, Citron) are kept for transparency; each
card says what it tested and why it wasn't chosen.
- Research write-ups and the full, audited measurement history behind the numbers above:
  [github.com/aiddevgen-dev/aidevgen-findings](https://github.com/aiddevgen-dev/aidevgen-findings).

## Local LLM deployment

Want models like these running privately on your own machines? aidevgen builds [private AI](https://aidevgen.org/private-ai/)
and [on-premise AI](https://aidevgen.org/on-premise-ai/) deployments: [self-hosted LLMs](https://aidevgen.org/self-hosted-llm/) on
CPU-only servers, consumer GPUs or mixed setups, with nothing leaving your network. The same
measurement-first approach behind this engine goes into every deployment.

**Get in touch: [aidevgen.org/getintouch](https://aidevgen.org/getintouch/)** · hello@aidevgen.org

## Acknowledgements

aidevgen is built on [llama.cpp](https://github.com/ggml-org/llama.cpp). A few pieces adapt
open-source work: prompt resume, tool-turn checkpoints and row-split lookup are adapted from
openset-llm; some CPU kernel ideas come from ik_llama.cpp and colibri. The license texts of these
upstream components are in [`licenses/`](licenses/).

## License

**AIDevGen License.** The aidevgen engine is released under the AIDevGen Community License,
Version 1.0 — see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE). Free for any use including
commercial, with no revenue cap and never any payment, on two conditions: display
"Powered by AIDevGen" in products or distributions that use it, and, if your organization's annual
revenue is above USD 100,000 and you use it commercially, register for free at
[aidevgen.org/getintouch](https://aidevgen.org/getintouch/) or hello@aidevgen.org.

Upstream llama.cpp and the other open-source components this project incorporates or adapts keep
their own original licenses; their texts are in [`licenses/`](licenses/).
