# Using the aidevgen engine

A guide to running Qwen4-35B-A3B locally. Every speed number in this guide was measured on the
**Windows** build, on one machine: a Ryzen 9 5900X, 64 GB RAM, and an RTX 3060 12 GB; other Windows hardware
is expected to work but was not measured. **The Linux build has no speed measurements yet** — it
has only been functionally tested by running it in a clean Ubuntu 22.04 container, not benchmarked.

**Which version do I have?** Run `llama-server.exe --version` (Linux: `./llama-server --version`) in the aidevgen folder.
This guide describes the **current release, v1.2.5**. What it marks "v1.2.5" does **not** exist on v1.2.4
or older. Anywhere it says "needs v1.2.4", that behavior does not exist on v1.2.3prod or older; where it
says "as of v1.2.2" or "requires v1.2.2", it does not exist on a build older than v1.2.2. If `--version`
doesn't print `aidevgen: 1.2.5` or newer,
download the [latest release](https://github.com/aiddevgen-dev/aidevgen-engine/releases/latest) to get it.
On **v1.2.3** (without "prod"), the Kiwi and Durian models could download the small drafter file
instead of the model; v1.2.3prod and newer fix that.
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
line naming the hardware it found on your computer; the setup it picked for this PC (v1.2.4; press
Enter to start it); download progress the first time only, while
it fetches the model for that setup (later launches reuse the saved copy); "Opening the chat
in your browser…", after which your browser opens on its own to the chat page at
`http://127.0.0.1:8080` (or the next free port up to 8089, if 8080 is already taken); a
tokens-per-second line after each reply; and any error message, described below. Details are also
written to `aidevgen-log.txt`, saved next to the launcher.

aidevgen picks the model and the setup for your PC, shows it, and starts it when you press Enter.
The screen says "Best for your PC" and has these keys: M (which model), W (where it runs), P (quality
against speed), C (how much of a chat it remembers), D (every choice, with its speed), H (help) and
Q (quit).

A model does not have to fit in memory completely. It stays on the drive, and each word needs only a
small part of it. Memory size decides how fast it runs, not whether it runs. `aidevgen --dothemath`
(v1.2.4) shows every choice for your PC, with how fast each is expected to be (an estimate); add
`--details` to see why. From v1.2.5 it also shows the longest chat of each choice, and a speed your PC
measured itself with `--benchmark` replaces the estimate. The launcher gives one of four answers for a setup: **full speed**, **slower** (part is read from the
drive), **very slow**, or **cannot run**. The only thing that stops a start is no room on the drive for
the download. No speed is promised for PCs with little memory.

The model downloads once (about 34 GB for Mango, 31 GB for Cherry, 27 GB for Durian, 21 GB for Kiwi
or 17 GB for Ternberry) into llama.cpp's shared model cache on your computer. Every later launch
reuses it. Make
sure you have at least 40 GB of free disk space before the first run, whichever model aidevgen
picks. That cache is the standard Hugging Face cache, not this download's own folder:
`%USERPROFILE%\.cache\huggingface\hub` on Windows, `~/.cache/huggingface/hub` on Linux (unless
`LLAMA_CACHE` or `HF_HOME` is set). Deleting the aidevgen folder does **not** delete the
downloaded model — delete the model's own folder in that cache instead to free the space.

If a setup does not start, aidevgen tries the next lower one by itself and says so. If that one uses
another model, it is a separate download, so keep room for it.

If something goes wrong:

| Message | Meaning | What to do |
|---|---|---|
| Not enough room on the drive | The drive where the model is saved has no room for the download. This is the only thing that stops a start | Free space on that drive, or pick a smaller model |
| The AI engine ran out of free memory while it was starting | Often other programs were using the memory | Close other programs (especially games and other AI apps), or restart your computer, then open aidevgen again |
| The AI engine ran out of memory in the middle of a chat (v1.2.5) | A long chat on the processor grew past the free memory | Close other programs, or start with a shorter `--context` |
| No internet connection / the download failed | The first-run model download was interrupted | Check your connection and relaunch aidevgen — it resumes the download instead of starting over |
| Another program is using the ports or the model | Something else has port 8080-8089 or the model file open | Close other AI programs and relaunch |

See `README-FIRST.txt`, included in the download, for the same information in one place.

### Choosing it yourself: which model, where it runs, which profile, how long a chat (needs v1.2.4)

You do not have to choose anything. If you want to, open a terminal in the aidevgen folder. These are
the options (`--help` lists them too):

```
aidevgen                    picks the best setup for this PC and shows it. Enter starts it.
aidevgen --dothemath        shows every choice for this PC, with its speed.
aidevgen --model kiwi       starts Kiwi at once, no questions.

You can choose four things (leave any out and aidevgen picks it):
  1. Model:        --model NAME     mango, cherry, kiwi, durian, ternberry
  2. Where:        --where PLACE    cpu, gpu, hybrid
  3. Profile:      --profile NAME   exact, exact_fast, high, balanced, fast, faster, turbo, turbo_plus
  4. Chat length:  --context SIZE   8k, 16k, 32k, 64k, 128k ... 1m, auto
  Chats:           --chats N
  Chat memory:     --chat-bits N    4, 8, 16

Examples:
  aidevgen --model kiwi
  aidevgen --model durian --where cpu --profile balanced
  aidevgen --model kiwi --where cpu --profile balanced --context 64k

Help on one option:   aidevgen --help model
More options:         --threads N  --benchmark  --help
For apps:             --json  --no-browser  --port N
Older options:        --exact  --force <plan>  --redetect
```

In Windows PowerShell write `.\aidevgen`, and on Linux `./aidevgen`, where this says `aidevgen`.

**Model.** `--model mango`, `--model cherry`, `--model kiwi`, `--model durian` or `--model ternberry`
starts that model by name, without the selection screen. Durian is uncensored and is never picked automatically: you ask for it
by name. Each model has its own page at [huggingface.co/aidevgen](https://huggingface.co/aidevgen).

**Where it runs.**

| Option | Meaning |
|---|---|
| `--where cpu` | Processor only; the model is read into RAM. Works on every PC |
| `--where hybrid` | The graphics card computes, with RAM behind it |
| `--where gpu` | Everything a word needs is on the graphics card |

If the card cannot hold what `--where gpu` needs, aidevgen does not stop: it runs with the next setup down
(hybrid, or the processor) and says so.

**Profile.** `--profile NAME`:

| Profile | What it means |
|---|---|
| `exact` | Identical output. It does not get the new processor speed-up |
| `exact_fast` | exact's settings with the speed-ups and the small chat memory: replies can differ in wording. `--chat-bits 16` brings them closer to `exact` |
| `high`, `balanced` | Small quality cost (how much differs per model, see the model's card) |
| `fast`, `faster`, `turbo` | No passed quality check |
| `turbo_plus` | No passed quality check, expect some degraded replies |

The processor speed-up is on with every profile except `exact`. If you leave the profile out, aidevgen
uses `exact` where an NVIDIA card does the work, and `balanced` otherwise.

From v1.2.5, where only the processor works, the launcher also does not try a guessed word that the engine
is not sure enough of, with every profile except `exact`. This can change the wording too, so
`--chat-bits 16` alone does not give the replies of `exact` there. For those, use `exact`.

**Chat memory (v1.2.5).** The chat memory is what the model keeps of the chat so far. `--chat-bits` says how
precisely it is kept:

| `--chat-bits` | What it means |
|---|---|
| `4` | The smallest, so longer chats fit in the same memory. The default with every profile except `exact` |
| `8` | In between |
| `16` | The largest, as in v1.2.4. The default with `exact`, and on cards that are not NVIDIA |

A value you type wins. With 4 or 8 bit, replies can differ in wording from 16 bit; no quality loss was measured
in our tests (chats up to 131k tokens). 4 and 8 bit were not tested on cards that are not NVIDIA.
`aidevgen --help chat-bits` explains it.

**How much of a chat it remembers.** `--context SIZE` is the length of one chat. Left out, it is 8k
(8,192 tokens). A token is a piece of a word, and k means 1024 tokens. A plain number of tokens works
too; the range is 2k to 1m. From v1.2.5 `--context auto` takes the longest chat that fits this PC at full speed
for the chosen setup.

| Option | About how many words of one chat | Memory for one chat at 16 bit (estimate) |
|---|---|---|
| `--context 8k` | 6,100 (the usual size) | 0.2 GB |
| `--context 16k` | 12,000 | 0.5 GB |
| `--context 32k` | 25,000 | 0.9 GB |
| `--context 64k` | 49,000 | 1.9 GB |
| `--context 128k` | 98,000 | 3.8 GB |

With 4 or 8 bit chat memory (v1.2.5) a chat takes less than this; `aidevgen --dothemath --details` shows the
numbers for your choice (estimates). The sizes go on to `256k`, `512k` and `1m` (about 790,000 words, the
limit of the model itself).

A longer chat takes memory where the model runs: on the graphics card, or in the PC's memory when the
processor does the work. aidevgen keeps the length you asked for; if that needs a smaller setup, it says
what that costs. With `--chats N` every chat gets this size. When a chat is nearly full, aidevgen says
so in its window, and again when it is full: start a new chat, or start aidevgen with a larger
`--context`.

From v1.2.5 on Windows, where the processor does the work, the chat memory is taken as the chat grows and
not all at the start. If the PC runs out of memory while a chat grows, the engine stops with one plain
line. Where aidevgen expects that the chat may not fit, it switches this off, so that such a start fails at
once. On Linux this stays off in this release (the system would end the program without that line);
`AIDEV_KV_LAZY=1` switches it on.

Two things to know about long chats. A long text is read far more slowly on the processor than on a
graphics card: a text that fills a 64k chat takes minutes there before the reply starts. And the chat
itself is never read from the drive, so a chat length that alone needs more memory than the PC has may
not start; aidevgen says so before it tries (from v1.2.5 also as "may not start" in the `--dothemath` table).

**The longest chat (v1.2.5).** `--dothemath` has a column with the longest chat of each choice: the longest of
8k, 16k and so on up to 1m at which that choice still runs at the same place and with the same answer (full
speed stays full speed), counted to the end of a reply. `--context auto` starts with it. It does not mean that
a full chat is as fast as an empty one: a full chat replies more slowly, and `--dothemath` shows that speed
(an estimate) next to the length. Above 131k tokens nothing was measured by us.

**Small graphics cards (v1.2.5).** When the card cannot hold everything, aidevgen gives things up in a fixed
order, only as far as needed, and says which:

1. a smaller cache of experts on the card, while it still holds the guessed words;
2. no words guessed ahead;
3. reading a long text in smaller pieces, so reading takes longer;
4. a smaller cache still;
5. less of the model on the card (the processor and RAM take more);
6. it says that this chat length does not fit, and, where 4 bit chat memory would make it fit, says that too.

It never lowers the chat-memory precision by itself. Small cards were tried only as stand-ins on one 12 GB
card, not on real small cards.

**Other options.**

- `--chats N` runs several chats at once.
- `--dothemath` shows every choice for this PC, with its speed; type a number to start one, or T and a
  number to measure it first. These speeds are estimates, not measurements, except where it says that your
  PC measured one (v1.2.5). From v1.2.5 it also shows the longest chat of each choice, the speed with a full
  chat, the reading speed and what a small card gave up. `--dothemath --details`
  adds the technical reason, the memory numbers and the full command under every choice.
- `aidevgen --help model` explains one option. The pages are `model`, `where`, `profile`, `context`,
  `chat-bits` (v1.2.5), `chats`, `threads`, `benchmark`, `dothemath` and `json`.
- The older options `--exact`, `--force <plan>` and `--redetect` still work. `--threads N` and
  `--benchmark` work as before. From v1.2.5 what `--benchmark` measures is also saved on your PC, and
  `--dothemath` uses it: that choice shows the measured speed, and the other estimates are corrected with it.

### What was tested (v1.2.5)

v1.2.5 was tested on one PC (Ryzen 5900X, 64 GB RAM, RTX 3060 12 GB). Small-card and 4-core results are
stand-ins from that PC. Chats above 131k tokens were started and answered; quality was not measured there.
Replies of every profile except `exact` can differ in wording from v1.2.4; no quality loss was measured.
Not tested: any other graphics card, two cards, 4 or 8 bit chat memory on cards that are not NVIDIA (they keep
16 bit), Mac, a real 4-core PC, a real PC with little RAM. No gain is claimed for `exact`.

### What was tested (v1.2.4)

v1.2.4 was tested on one PC (Ryzen 5900X, 64 GB RAM, RTX 3060 12 GB). Small-RAM and small-card cases
were run as stand-ins on that PC. Not tested: any other graphics card, two or more cards, cards with
16 GB or more, AMD and Intel cards, Mac. No gain is claimed for `exact`.

Chat lengths that were run on that PC, each with one chat: 16k, 32k, 64k and 128k on the graphics card
(Cherry), and 16k, 32k and 64k on the processor (Kiwi). In every run the model read a text that filled
the chat and still recalled its first line. Not run: chats longer than that, 128k on the processor, and
several long chats at once.

## 2. The fastest way to run `llama-server` yourself

Everything below is optional — for running a specific configuration or scripting something
yourself; the launcher above already applies the same settings automatically. These are the
**recommended commands**: one per device, built from the settings behind the speed figures on
this page (the CPU commands now add `--dld-profile exact_fast`), with only the `-hf` repo name (and
`-t`, set for your processor) changing between models. Leaving out the speculative-decoding or `AIDEV_*` lines costs real speed — see the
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

The flags are identical on both operating systems; the ~22 tok/s figure is from the Windows build,
measured before v1.2.3 and without `exact_fast`
(see the note at the top of this page — Linux has no speed measurements yet).

**As of aidevgen engine v1.2.2, nothing below needs to be set by hand for this model.** The
`AIDEV_*` lines earlier versions of this guide showed here are no longer required — see
[AIDEV_* defaults for qwen4exp models](#aidev_-defaults-for-qwen4exp-models-v122) below for why.
Setting any of them yourself still works and still overrides the default.

**The two commands below need aidevgen engine v1.2.4 or newer.** They use `--dld-profile exact_fast`.
From v1.2.5 `exact_fast` is exact's settings with the speed-ups and the small chat memory: replies can differ
in wording. For replies closer to `exact`, add `-ctk f16 -ctv f16` to the command. On v1.2.3 or older,
write `exact` instead.

Windows — save as `run-cpu.bat` in the aidevgen folder and double-click it:

```bat
rem Needs aidevgen engine v1.2.4 or newer, because of --dld-profile exact_fast.
cd /d "%~dp0"
"%~dp0llama-server.exe" -hf aidevgen/Mango-Qwen4-35B-A3B-GGUF -dev none ^
  -ngl 0 -ot "per_layer_token_embd.weight=CPU" -lm none --lazy-mode off -nr ^
  -c 8192 -np 1 --jinja -t 8 ^
  --port 8080 --host 127.0.0.1 --cors-origins localhost ^
  --dld-profile exact_fast ^
  --spec-type draft-mtp --spec-draft-n-min 0 --spec-draft-n-max 1 --spec-draft-p-min 0 ^
  --spec-draft-vocab draft_vocab_65536.txt
pause
```

Then open `http://127.0.0.1:8080` in your browser.

Linux — save as `run-cpu.sh` in the aidevgen folder, `chmod +x run-cpu.sh`, then run it:

```sh
# Needs aidevgen engine v1.2.4 or newer, because of --dld-profile exact_fast.
cd "$(dirname "$0")"
./llama-server -hf aidevgen/Mango-Qwen4-35B-A3B-GGUF -dev none \
  -ngl 0 -ot "per_layer_token_embd.weight=CPU" -lm none --lazy-mode off -nr \
  -c 8192 -np 1 --jinja -t 8 \
  --port 8080 --host 127.0.0.1 --cors-origins localhost \
  --dld-profile exact_fast \
  --spec-type draft-mtp --spec-draft-n-min 0 --spec-draft-n-max 1 --spec-draft-p-min 0 \
  --spec-draft-vocab draft_vocab_65536.txt
```

#### AIDEV_* defaults for qwen4exp models (v1.2.2+)

As of aidevgen engine v1.2.2, the engine checks the loaded GGUF's own `general.architecture` field
at load time. When it reads `qwen4exp` — the architecture every model aidevgen ships itself uses
(Mango, Cherry, Kiwi, Durian, Ternberry) — it turns the `AIDEV_*` speed flags described under
[Settings that matter](#settings-that-matter) below on by itself, with no `set`/`export` line
needed. From v1.2.4 that is 14 flags with `--dld-profile exact` or with no `--dld-profile`, and 20
with any other profile (the six extra ones are the processor speed-up). From v1.2.5 there are two more for every
profile and one more for every profile except `exact` (the three switches for long chats below): 16 and 23 on
Windows. If you set any of them yourself first (`0` or `1`), your value always wins over the
automatic default — this feature only changes what happens when a flag is left unset. Loading any
other GGUF (a different architecture), or loading a `qwen4exp` file on an aidevgen build older than
v1.2.2, behaves exactly as before: nothing is set automatically, and each flag needs its own
`set`/`export` line to turn on. Confirm your build has this behavior with
`llama-server.exe --version`: look for `aidevgen: 1.2.2` or newer. Measured one-click gain,
v1.2.1 → v1.2.2, same launcher argv on both sides, short paired run (2 alternating cycles) on the
Ryzen 9 5900X reference machine (this figure is the combined effect of every v1.2.2 default
together — the AIDEV_* auto-on above, `--dld-profile balanced`, and `--mtp-override` — not this
one default in isolation): Mango, CPU, 12 threads, 24.4 → 28.6 tok/s (+16.9%); Cherry, RTX 3060
12 GB, 73.1 → 77.8 tok/s (+6.5%). See RELEASE_NOTES for the full table.

Six of these flags are new in v1.2.4 and speed up processor-only use. They are on with every
`--dld-profile` except `exact`. If you suspect one of them, turn it off with `set AIDEV_HEAD_TOP=0`
(Windows) or `export AIDEV_HEAD_TOP=0` (Linux). `AIDEV_HEAD_SCREEN=0` turns off only the 1-bit copy of
the output layer and frees about 83 MB of RAM.

#### Chat memory and long chats with `llama-server` (v1.2.5)

With a `--dld-profile` other than `exact`, the engine keeps the chat memory at 4 bit by itself, on the
processor and on NVIDIA cards. So the processor commands above, with `exact_fast`, use 4 bit. To choose it
yourself, add:

| Chat memory | Options |
|---|---|
| 4 bit | `-ctk q4_0 -ctv q4_0` |
| 8 bit | `-ctk q8_0 -ctv q8_0` |
| 16 bit (as in v1.2.4) | `-ctk f16 -ctv f16` |

What you type wins, also `f16`. It stays 16 bit by itself with `--dld-profile exact`, with no `--dld-profile`,
with `-fa off` and on cards that are not NVIDIA.

Three engine switches are new. `AIDEV_KV_LAZY` (chat memory in RAM is taken as the chat grows) and
`AIDEV_IDXCACHE_TRIM` (a smaller index, same replies) are on by themselves for the Qwen4 models aidevgen
ships (`AIDEV_KV_LAZY` on Windows only; on Linux set it to `1`). `AIDEV_CKPT_KEEP_FIRST` (keeps the saved
state after the system prompt) is on with every `--dld-profile` except `exact`. Set one to `0` to turn it
off.

If you keep saved chats (`--slot-save-path`): a chat file saved by v1.2.4 with `--dld-profile exact`, or with a
`-ctk` / `-ctv` you still type, is loaded and goes on as it did in v1.2.4. One saved with another profile was
kept at 16 bit, and v1.2.5 keeps 4 bit there: the server refuses it with one line that names the options it
needs (`-ctk f16 -ctv f16`), keeps running, and reads the text again. A chat file is also refused, as before,
with another number of guessed words (`--spec-draft-n-max`) than it was saved with.

Use the same two commands for any other CPU variant — just change the `-hf` repo name:

| Variant | `-hf` repo |
|---|---|
| Mango (standard, recommended default) | `aidevgen/Mango-Qwen4-35B-A3B-GGUF` |
| Durian (uncensored) | `aidevgen/Durian-Qwen4-35B-A3B-Uncensored-GGUF` |
| Kiwi (1-bit, for low-RAM machines) | `aidevgen/Kiwi-Qwen4-35B-A3B-1bit-GGUF` |
| Ternberry (ternary, the smallest download) | `aidevgen/Ternberry-Qwen4-35B-A3B-Ternary-GGUF` |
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
- The `AIDEV_*` speed flags (CPU only): the verified CPU speed stack (+13.86% on the reference
  machine from the original ten, plus 3 more added since that add roughly +28-30% long-prompt
  processing speed). From v1.2.4, every profile except `exact` turns on six more (see above).
  **As of v1.2.2, these default to
  on automatically whenever the loaded GGUF's `general.architecture` is `qwen4exp`** (aidevgen's own
  Mango/Cherry/Kiwi/Durian/Ternberry models) — see
  [AIDEV_* defaults for qwen4exp models](#aidev_-defaults-for-qwen4exp-models-v122) above. Setting
  any of them to `0` or `1` yourself always overrides the default, on any architecture. On a
  non-`qwen4exp` GGUF, or on a build older than v1.2.2, nothing is automatic — set them by hand as
  shown in earlier versions of this guide, or that part simply runs the plain code path.
- `--dld-profile NAME` and `--mtp-override FILE` (measured on Durian, Mango, Cherry, and Kiwi — see
  each model's own card for its numbers): a single flag to pick a speed/quality recipe, and a flag
  to swap in an updated speculative-decoding drafter head. `--mtp-override` changes the drafter
  only: speculative decoding's own verification step checks every drafted token against the model.
  `--dld-profile`'s 9 recipes are **not all the same kind of
  change**: `exact` is lossless everywhere; `exact_fast` (v1.2.4) is exact's settings with the speed-ups
  and, from v1.2.5, the small chat memory: replies can differ in wording (`-ctk f16 -ctv f16` brings them
  closer to `exact`);
  `high`/`balanced` carry a real, measured (KL-checked)
  quality cost that differs per model — check the specific model's card, don't assume one model's
  number applies to another; `fast`/`faster`/`turbo`/`turbo_plus` are research-only (real speed, no
  accuracy check at all); `extra_fast` is known broken (loops) on every model, a generic engine bug.
  Both flags are aidevgen-engine-only; other engines ignore `--dld-profile`/`--mtp-override`
  entirely (they won't even recognize the flags) and plain-ignore the `AIDEV_*` lines.
- `-dev none` on CPU: the download bundles GPU backends too; this keeps all work on the processor.
  On GPU use `-dev CUDA0` or `-dev Vulkan0`.
- `AIDEV_GPU_CC_CHECK`: the engine stops at start when the PC has an NVIDIA card that this build does
  not cover (cards older than the GTX 1000 series are such cards), even when that card is not used.
  `AIDEV_GPU_CC_CHECK=0` switches that test off. The launcher sets it by itself for a start that does
  not use such a card, so launcher users need to do nothing. If you run `llama-server` by hand on such
  a PC, set it yourself: `set AIDEV_GPU_CC_CHECK=0` (Windows) or `export AIDEV_GPU_CC_CHECK=0` (Linux).
  This was not tested on a real card of that age.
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
| CPU without the `AIDEV_*` speed lines, on a non-`qwen4exp` model or an aidevgen build older than v1.2.2 | Slower (the original ten measured +13.86% combined; the 3 added since add roughly +28-30% more on long prompts) | On `qwen4exp` models (Mango/Cherry/Kiwi/Durian/Ternberry) with v1.2.2+, this is automatic — nothing to do. Otherwise, set the `AIDEV_*` variables before launching |
| On CPU, `-t` set to the number of threads instead of physical cores | Slower — threads share each core | Use your processor's physical core count, or a little below it |
| Forgetting `-dev none` on CPU with this download | GPU backends can take part of the work | Always pass `-dev none` for a CPU-only run |
| GPU without `-cmoe` and a cache size | The model doesn't fit / spills | Add `-cmoe --moe-cache-mib N --moe-cache-cpu-share 0` |
| A cache that leaves less than about 4000 MiB of video memory free | Out-of-memory errors | Lower `--moe-cache-mib` |
| Other programs using the graphics card, or heavy programs running | Slower, and on GPU less room for the cache | Close them before starting |
| A laptop on battery / power-saving mode | Slower | Plug in and use best-performance power mode |
| RAM running at its slow default speed, or as a single stick | CPU speed is limited by memory speed | Check Task Manager → Performance → Memory "Speed" and "Slots used"; enable XMP/EXPO in the BIOS |
| Two servers running at once | Slower | Run one copy at a time |

### Low-memory PCs

With little RAM, a model still runs: part of it is read from the drive, so replies are slow, and much slower from a hard disk than from an SSD. `aidevgen --dothemath` (v1.2.4) shows what to expect on your PC (an estimate). The command further down is a hand-run low-memory setup for Kiwi, the smaller, lower-quality model, written for PCs with about 16-26 GB of system RAM. The default 8 GB prompt cache competes with the model for RAM, so `--cache-ram 0` disables it.

As of v1.2.2, this low-memory command also gets the `AIDEV_*` speed-stack flags
automatically (the same `qwen4exp`-architecture check described above) — previously this exact
command never set them by hand, so this is a free addition here, not something that needs any
change to the command below. The speed effect has not been separately measured in this specific
low-RAM configuration (RAM-tier eviction dominates at this memory size); the +13.86%/+28-30%
figures above are from the full-RAM reference machine, not this case.

From v1.2.4 the command below also names `--dld-profile exact_fast` for the new processor speed-up
(**needs v1.2.4**; on v1.2.3 or older, write `exact` instead). It takes about 83 MB more RAM, and its
speed has not been measured in this low-memory setup.

This is the hand-run command:

Windows:

```bat
rem Needs aidevgen engine v1.2.4 or newer, because of --dld-profile exact_fast.
cd /d "%~dp0"
set AIDEV_RAM_TIER=auto
set AIDEV_EXPERT_PREFETCH=1
"%~dp0llama-server.exe" -hf aidevgen/Kiwi-Qwen4-35B-A3B-1bit-GGUF -dev none ^
  -lm mmap --lazy-mode off -nr -c 8192 -np 1 --jinja -t 8 ^
  --ctx-checkpoints 1 --cache-ram 0 --dld-profile exact_fast ^
  --port 8080 --host 127.0.0.1 --cors-origins localhost
pause
```

Linux:

```sh
# Needs aidevgen engine v1.2.4 or newer, because of --dld-profile exact_fast.
cd "$(dirname "$0")"
export AIDEV_RAM_TIER=auto AIDEV_EXPERT_PREFETCH=1
./llama-server -hf aidevgen/Kiwi-Qwen4-35B-A3B-1bit-GGUF -dev none \
  -lm mmap --lazy-mode off -nr -c 8192 -np 1 --jinja -t 8 \
  --ctx-checkpoints 1 --cache-ram 0 --dld-profile exact_fast \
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
  data point. The one-click launcher of that time refused to start on this PC because of its RAM
  (v1.2.4 does not refuse for RAM size), and the integrated GPU is correctly ignored (no discrete-GPU fallback exists for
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

To benchmark your machine's performance, run `aidevgen --benchmark`. Results are written to `aidevgen-benchmark.txt` next to `aidevgen-log.txt`. Send that file with any performance report. From v1.2.5 the result is also saved on your PC, and `--dothemath` uses it.

**Thread count:** use `--threads N` to override the default thread count (the launcher picks physical core count automatically).

**Low-memory testing:** the older name `--force cpu-lowram` still works. It starts Kiwi on the processor in the low-memory setup, whatever RAM the PC has. It cannot be combined with a model, a place or a profile.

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

### Using aidevgen from another program (needs v1.2.4)

Another program can start aidevgen and read what it does, for example:

```
aidevgen --model kiwi --where cpu --port 8090 --no-browser --json
```

- `--json`: standard output carries only JSON, one object per line, in plain ASCII (other characters are
  written as `\uXXXX`). There is no screen, no question, no "Press Enter" and no browser. The log file
  is written as always.
- `--no-browser`: the chat page is not opened. Setting the environment variable
  `AIDEVGEN_NO_BROWSER=1` does the same.
- `--port N`: the port for the chat API, from 1024 to 65535. If it is taken, aidevgen reports an error
  and stops with exit code 6. No other port is tried, because a program expects this one. Without
  `--port`, the first free port from 8080 to 8089 is used.

The events of `--json`. Words in capitals stand for values. The names are a promise from now on: new
fields may be added later, none will be renamed.

```
{"event":"plan","pc":PC,"setup":SETUP}                       once, before anything starts
{"event":"download","model":"kiwi","bytes_left":21155090688}  only when the model is not on the drive yet
{"event":"starting","model":"kiwi","port":8080}
{"event":"retry","reason":"did_not_start","setup":SETUP}      a start failed; the next lower setup is tried
{"event":"ready","url":"http://127.0.0.1:8080","api":"http://127.0.0.1:8080/v1","model":"kiwi","where":"cpu",
 "profile":"balanced","context":8192,"chats":1}
{"event":"speed","tokens_per_second":NUMBER}                  after each reply
{"event":"warning","code":"chat_nearly_full","used":7100,"limit":8192}
{"event":"error","code":CODE,"message":"one plain sentence"}
{"event":"stopped","exit_code":0}                             always the last line
```

```
CODE:    bad_option | cannot_run | download_failed | did_not_start | port_taken | chat_full | other

SETUP:   {"model":"kiwi","where":"cpu","profile":"balanced","context":8192,"chats":1,"quality":"good",
          "answer":"full_speed","speed_estimate":NUMBER,"downloaded":true,"command":"aidevgen --model kiwi ..."}
answer:  full_speed | slower | very_slow | cannot_run

PC:      {"ram_gb":64,"cores":12,"drive":"ssd","cards":[{"name":"NVIDIA GeForce RTX 3060","memory_gb":12.0,
          "free_gb":10.9,"backend":"CUDA","usable":true}]}
drive:   ssd | hdd | removable | unknown
```

From v1.2.5 each SETUP has more fields at its end: `chat_bits` (4, 8 or 16), `longest_chat` (tokens; 0 = not
counted), `speed_estimate_full_chat` and `reading_speed_estimate` (tokens a second; 0.0 = no estimate),
`gave_up` (a list of short words for what a small card gave up), `may_not_start` and `low_page_file` (true or
false), and `speed_source` (`estimate`, `measured` or `corrected`; with `measured`, `speed_estimate` is the
speed this PC measured). `ready` ends with `chat_bits`.

- `aidevgen --dothemath --json` prints exactly one line, `{"event":"choices","pc":PC,"setups":[...]}`,
  and stops with exit code 0. Each entry of `setups` is a SETUP with two more fields: `"n"` (its number,
  starting at 1) and `"recommended"` (`true` or `false`).
- `aidevgen --benchmark --json` prints the events above and then, before `stopped`,
  `{"event":"benchmark","tokens_per_second":NUMBER,"setup":SETUP}`.

The exit codes are fixed:

| Exit code | Meaning |
|---|---|
| 0 | Fine |
| 1 | Another error |
| 2 | A wrong option, name or value |
| 3 | Cannot run: no room on the drive |
| 4 | The download failed |
| 5 | Did not start: every try failed |
| 6 | The port given with `--port` is taken |

Good to know:

- Only one aidevgen runs at a time for each user. A second start reports an error with the code `other`
  and stops with exit code 1.
- `stopped` is the last line whenever aidevgen ends by itself or is stopped with Ctrl+C. If your program
  ends aidevgen by force, there is no last line.
- `"n"` in `choices` is the row number of the `--dothemath` screen: typing 3 there and `"n":3` are the
  same setup.
- `speed_estimate` 0.0 means there is no estimate, and `free_gb` 0.0 means the free card memory is not
  known. `cards` is empty with `--where cpu`, because the cards are not looked at then.
- `speed` is left out for replies shorter than 8 tokens.
- A full chat gives the error `chat_full`, also when a reply is cut short because the chat filled up while
  it was written. aidevgen keeps running: start a new chat.
- `--help` always prints text, also with `--json`.
- Pass `--json` whenever a program starts aidevgen. Without it aidevgen behaves as for a person: after an
  error it waits for Enter before it ends.
- The older `--force` form sends no `plan` event.

`aidevgen --help json` explains these options too.

## 4. If something goes wrong

| Message or symptom | Meaning | What to do |
|---|---|---|
| Launcher: cannot run, no room on the drive | There is no room on the drive for the download. This is the only thing that stops a start | Free space on the drive, or pick a smaller model |
| Launcher: the AI engine ran out of free memory while it was starting | The engine could not get the memory it needed when it started | Close other programs, or restart, then relaunch |
| Launcher: no internet connection / download failed | The first-run model download was interrupted | Check your connection and relaunch — it resumes |
| Launcher: another program is using the ports or the model | Something else has port 8080-8089 or the model file open | Close other AI programs and relaunch |
| A CPU instruction-set guard refuses to start | No CPU code path could load; a `ggml-cpu-*` file is missing | Re-extract the download; every `ggml-cpu-*` file must sit next to the exe |
| A GPU compute-capability guard refuses to start | Your NVIDIA GPU is not covered by this build. The engine stops even when the card is not used | The launcher handles this by itself. With `llama-server` by hand, set `AIDEV_GPU_CC_CHECK=0` and use `-dev Vulkan0` or `-dev none`, or build from source for your GPU (not tested on a real card of that age) |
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
