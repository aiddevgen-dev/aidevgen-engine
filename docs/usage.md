# Using the aidevgen engine

A guide to running Qwen4-35B-A3B locally. Every speed number in this guide was measured on the
**Windows** build, on one machine: a Ryzen 9 5900X, 64 GB RAM, and an RTX 3060 12 GB; other Windows hardware
is expected to work but was not measured. **The Linux build has no speed measurements yet** — it
has only been functionally tested by running it in a clean Ubuntu 22.04 container, not benchmarked.

**Which version do I have?** Run `llama-server.exe --version` (Linux: `./llama-server --version`) in the aidevgen folder.
This guide describes the **current release, v1.2.7**. It is the one to use. It holds everything of v1.2.6 and
v1.2.5. What the guide marks "v1.2.7" does **not** exist on v1.2.6 or older, what it marks "v1.2.6" does **not**
exist on v1.2.5 or older, and what it marks "v1.2.5" does **not** exist on v1.2.4
or older. Anywhere it says "needs v1.2.4", that behavior does not exist on v1.2.3prod or older; where it
says "as of v1.2.2" or "requires v1.2.2", it does not exist on a build older than v1.2.2. If `--version`
doesn't print `aidevgen: 1.2.7` or newer,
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

From v1.2.6 aidevgen also measures your PC by itself: the first time it starts a setup, a short speed
check runs before the chat opens, and you can skip it (see [Your PC is measured by itself](#chats-v126)).

A model does not have to fit in memory completely. It stays on the drive, and each word needs only a
small part of it. Memory size decides how fast it runs, not whether it runs. `aidevgen --dothemath`
(v1.2.4) shows every choice for your PC, with how fast each is expected to be (an estimate); add
`--details` to see why. From v1.2.5 it also shows the longest chat of each choice, and a speed your PC
measured itself with `--benchmark` (from v1.2.6 also at the first start of a setup) replaces the estimate. The launcher gives one of four answers for a setup: **full speed**, **slower** (part is read from the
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

From v1.2.6 your finished chats are also kept on the drive, in a folder `chats` in that model's folder of
the same cache (see [Chats](#chats-v126)). Deleting the aidevgen folder does not delete them; deleting the
model's folder in the cache does.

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
  Chats:           --chats N        or auto
  Chat memory:     --chat-bits N    4, 8, 16
  Stored chats:    --chat-store FOLDER or off, --chat-store-size SIZE

Examples:
  aidevgen --model kiwi
  aidevgen --model durian --where cpu --profile balanced
  aidevgen --model kiwi --where cpu --profile balanced --context 64k

Help on one option:   aidevgen --help model
More options:         --threads N  --benchmark  --library NAME  --help
For apps:             --json  --no-browser  --port N  --self-measure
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

From v1.2.7, on a PC whose only graphics are built-in or belong to another card library (OpenVINO excepted),
`--where gpu` and `--where hybrid` use that graphics when the model can run there, as an untested card type (see
[Other card types](#other-card-types-v127)).

<a name="pick-a-profile"></a>
**Profile: more speed with one word.** `--profile NAME`.

For every word it writes, the model picks 8 experts (parts of itself) and adds up their work. Most of the
result comes from the few it rates highest. A profile says how many of the 8 are used: fewer experts, less
work, more speed. Switching is one word: nothing is installed or changed, and `--profile exact` always brings
the model's own answers back.

| Profile | Experts used | Use it for | What we know |
|---|---|---|---|
| `exact` | 8 of 8 | Tests, comparisons, anything that must be the model's own answer | Identical output. It does not get the new processor speed-up |
| `exact_fast` | 8 of 8 | The same settings, faster | exact's settings with the speed-ups and the small chat memory: replies can differ in wording. `--chat-bits 16` brings them closer to `exact` |
| `high` | 6 of 8 | When quality comes first and you still want more speed | Small quality cost, measured (how much differs per model, see the model's card) |
| `balanced` | 5 of 8 | **Everyday use: start here** | Small quality cost, measured (see the model's card). On Durian its accuracy test showed no significant change. aidevgen takes it by itself wherever an NVIDIA card does not do the work |
| `fast` | 4 of 8 | Long chats, first drafts | Faster again. Its accuracy test is partly done |
| `faster` | 3 of 8 | Brainstorming, summaries, quick questions | Passed our short test. Its full accuracy test is still to come |
| `turbo` | 2 of 8 | When speed matters most | Experimental |
| `turbo_plus` | 2 of 8 | One step faster still | Experimental |

**How much faster.** On our reference PC (Ryzen 9 5900X, Durian, engine v1.2.1) the processor wrote 23.7
tokens per second with `exact`, 25.4 with `balanced`, 26.5 with `fast` and up to 32.9 with `turbo_plus`. Its
RTX 3060 card wrote 57.6 with `exact`, 64.7 with `balanced` and 72.6 with `turbo`. The
[Durian card](https://huggingface.co/aidevgen/Durian-Qwen4-35B-A3B-Uncensored-GGUF) has the full table. Your PC gives other numbers:
`aidevgen --benchmark --profile NAME` measures yours.

**How to choose.** Start with `balanced`. If the answers are as good as before for your work, go one step
faster. If you notice worse answers, go one step back. Then [tell us](https://github.com/aiddevgen-dev/aidevgen-engine/issues) which profile you use and for
what: these reports are how the faster profiles get their full quality check.

The processor speed-up is on with every profile except `exact`. If you leave the profile out, aidevgen
uses `exact` where an NVIDIA card does the work, and `balanced` otherwise. From v1.2.6, for a chat longer than
8k it can take `balanced` on an NVIDIA card too, when `exact` has too little room for the chat; the oldest part
after the start of the chat can then be forgotten. A profile you name is never changed.

From v1.2.6, where the processor does the work, `fast`, `faster`, `turbo` and `turbo_plus` read 256 in place of 512
blocks of a long chat: about 0.01 higher loss in our test, no fact lost.

From v1.2.5, where only the processor works, the launcher also does not try a guessed word that the engine
is not sure enough of, with every profile except `exact`. This can change the wording too, so
`--chat-bits 16` alone does not give the replies of `exact` there. For those, use `exact`.

**Chat memory (v1.2.5).** The chat memory is what the model keeps of the chat so far. `--chat-bits` says how
precisely it is kept:

| `--chat-bits` | What it means |
|---|---|
| `4` | The smallest, so longer chats fit in the same memory. The default with every profile except `exact` |
| `8` | In between |
| `16` | The largest, as in v1.2.4. The default with `exact` |

A value you type wins. With 4 or 8 bit, replies can differ in wording from 16 bit; no quality loss was measured
in our tests (chats up to 131k tokens). Until v1.2.5 a card that is not NVIDIA kept 16 bit. From v1.2.6 it
gets the same default as an NVIDIA card; that was tested on one NVIDIA card driven through Vulkan, not on an
AMD or Intel card.
From v1.2.7, a card used through AMD ROCm, Intel SYCL, Apple Metal, OpenCL or OpenVINO keeps 16 bit unless you
type a value. Built-in graphics through Vulkan follow the Vulkan default. None of these was run on a real device.
From v1.2.6, where the processor alone or a graphics card alone does the work and the chat memory is 4 bit,
aidevgen also keeps the memory of the part that guesses words ahead at 4 bit (before: 16). On the processor the
replies stayed the same word for word in our test, at the same speed. With a card, replies can differ in wording
from v1.2.5 (tested on one NVIDIA card, also driven through Vulkan; not on an AMD or Intel card). Where a card and
the processor share the work it stays 16 bit. With `llama-server` started by hand this is
`-ctkd q4_0 -ctvd q4_0`; the published commands do not carry it.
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

From v1.2.6, with every profile except `exact`, a long chat no longer needs a smaller setup: when a chat
length above 16k would not fit where the model runs, aidevgen keeps the model there, and the chat goes on
by forgetting its oldest part (see [Chats](#chats-v126)). Such a chat is full only when it reaches the chat
length.

Where the processor does the work, on Windows from v1.2.5 and on Linux from v1.2.6, the chat memory is taken
as the chat grows and not all at the start. If the PC runs out of memory while a chat grows, the engine
stops: on Windows with one plain line; on Linux the system ends it and aidevgen says so. Where aidevgen
expects that the chat may not fit, it switches this off, so that such a start fails at once.
`AIDEV_KV_LAZY=0` takes all chat memory at the start. On Mac this stays off; `AIDEV_KV_LAZY=1` switches it on.

Two things to know about long chats. A long text is read far more slowly on the processor than on a
graphics card: a text that fills a 64k chat takes minutes there before the reply starts. And the chat
memory in use is never read from the drive while a reply is written, so chat memory that alone needs more
than the PC has may not start; aidevgen says so before it tries (from v1.2.5 also as "may not start" in the
`--dothemath` table). From v1.2.6 the profiles other than `exact` can hold less chat memory than the chat
length, and forget the oldest part.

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

- `--chats N` runs several chats at once. From v1.2.6, `--chats auto` takes one or two (see
  [Chats](#chats-v126)).
- `--dothemath` shows every choice for this PC, with its speed; type a number to start one, or T and a
  number to measure it first. These speeds are estimates, not measurements, except where it says that your
  PC measured one (v1.2.5). From v1.2.5 it also shows the longest chat of each choice, the speed with a full
  chat, the reading speed and what a small card gave up. `--dothemath --details`
  adds the technical reason, the memory numbers and the full command under every choice.
- `aidevgen --help model` explains one option. The pages are `model`, `where`, `profile`, `context`,
  `chat-bits` (v1.2.5), `chats`, `threads`, `benchmark`, `dothemath` and `json`. From v1.2.6 the help also
  covers the new options, and from v1.2.7 `library`.
- `--library NAME` (v1.2.7) takes only the cards of one card library (see
  [Other card types](#other-card-types-v127)).
- The older options `--exact`, `--force <plan>` and `--redetect` still work. `--threads N` and
  `--benchmark` work as before. From v1.2.5 what `--benchmark` measures is also saved on your PC, and
  `--dothemath` uses it: that choice shows the measured speed, and the other estimates are corrected with it.

### Other card types (v1.2.7)

Until v1.2.6 the launcher used NVIDIA cards (CUDA), Vulkan cards with their own memory, and the processor. In a
package with another card library it ran on the processor, and the card was used only by starting `llama-server`
by hand. From v1.2.7 the launcher also knows:

- cards used through AMD ROCm, Intel SYCL, Intel OpenVINO, OpenCL (Snapdragon / Adreno graphics) and Apple Metal;
- built-in (integrated) graphics that share the memory with the processor, through Vulkan, and Apple chips through
  Metal.

**None of these card types was run on a real device. All of them are untested.**

Which card libraries are there depends on the download. The two tested downloads (Windows x64, Linux x64) hold
CUDA and Vulkan, so there this matters for built-in graphics. The other libraries are in the PREVIEW packages
for other systems.

**Listed, not picked.** Such a card is listed and marked "untested card type": nobody at aidevgen has run it on
such a card. It gets no speed estimate, and aidevgen does not pick it by itself.

**Used when you ask.**

| You type | What happens |
|---|---|
| `aidevgen --library NAME` | Only the cards of that card library are used. `NAME`: `cuda`, `vulkan`, `rocm`, `sycl`, `metal`, `opencl`, `openvino` |
| `aidevgen --where gpu` | Such a card is also used when the PC has no other usable card (no NVIDIA card and no Vulkan card with its own memory). Not for OpenVINO |

An OpenVINO card is used only with `--library openvino`. With no card for the library you name, the processor
does the work, and aidevgen says so. `--library` cannot be used together with the older `--force`.

An NVIDIA card that aidevgen uses through CUDA is a `cuda` card only: `--library vulkan` leaves it out and takes
only other cards, for example built-in graphics. On a PC with only that NVIDIA card, `--library vulkan` therefore
puts the work on the processor.

**Not every model on every library.** Some card libraries (Metal, SYCL, OpenCL, OpenVINO) cannot compute the
weight format of some models on the card. Then the processor does the work, and aidevgen says so.

**Shared memory.** Where the graphics share the memory with the processor, aidevgen puts the whole model on the
graphics or on the processor, never a part on each.

**Measured on your PC.** `aidevgen --benchmark` with the same choices measures the setup. After that the measured
speed is shown, and aidevgen can pick that setup by itself. A setup on an untested card type is not measured by
itself when it first starts; only `--benchmark` measures it.

**If the start on such a card fails,** aidevgen goes on with the processor. A `--benchmark` run tries nothing else.

**Chat memory.** A card used through ROCm, SYCL, Metal, OpenCL or OpenVINO keeps 16 bit unless you type
`--chat-bits`. Built-in graphics through Vulkan follow the Vulkan default.

**OpenVINO.** aidevgen sets `GGML_OPENVINO_DEVICE` itself for that start; a value you set by hand is replaced.

**On the screen.** `aidevgen --dothemath` lists the setups of untested card types that your PC has not measured in
a last block, each with "not measured" and the command that starts it. `aidevgen --help library` explains the
option, and `--help` lists `--library NAME` among the further options.

**What behaves differently from v1.2.6.** With `--where gpu` or `--where hybrid` on a PC whose only graphics are
built-in or belong to one of the new libraries (OpenVINO excepted), v1.2.6 put the work on the processor and said so. v1.2.7 uses that
graphics when the model can run there, and the processor otherwise or when that start fails. Without `--where` and
without `--library`, and as long as you have not measured an untested card, v1.2.7 picks exactly what v1.2.6
picked. This was checked by comparing 3,248,000 plans of 10,150 made-up PCs: all identical.

### Chats (v1.2.6)

v1.2.6 changes how chats are handled. Nothing here needs a setting. No speed or memory figures are published
for these parts.

**A reply nobody reads ends by itself.** If the page or program that asked for a reply is gone (a closed tab,
a closed app, a lost connection), the engine ends that reply after about 30 seconds, or at once when another
request is waiting for its place. Before v1.2.6 such a reply could go on until the chat was full, and the next
chat waited behind it. A reply that is still being read is not ended this way, also when its chat is not on
screen. A page that is loaded again in time gets the reply back. `AIDEV_UNREAD_GRACE` sets the seconds; `0`
means never, as before.

**Finished chats are kept on the drive.** With `aidevgen`, a chat is written to the drive as soon as its reply
has ended, by itself or because it was stopped. When you go on with that chat, also after a restart, it is
loaded and not read again, which takes a moment before the reply. A very short chat is not written; reading
it again takes about as long as loading it.

- Where: a folder `chats` in that model's folder of the Hugging Face cache. aidevgen shows its full path on the
  start screen and under `--dothemath`. `--chat-store FOLDER` names another folder, and `--chat-store off` keeps
  no chats.
- What is in it: your chats as the engine holds them, with what was written in them. Treat the folder like the
  chats themselves. Deleting a chat in the chat page does not delete its stored file.
- How much: `--chat-store-size SIZE`, a number with `g` (GiB) or `m` (MiB), for example `--chat-store-size 20g`.
  Left out, the limit is what the drive has free at the start plus what stored chats already take, less a
  reserve: the larger of 16 GiB and a tenth of the size of the drive.
- A long chat makes a large file, and the whole chat is written after every reply.
- Less writing: with `AIDEV_CHAT_STORE_APPEND=1` (off when not set), when a stored chat went on and is stored
  again, only what is new is written, in extra `.rows` files beside the chat's `.chat` file.
- Writing in the background: with `AIDEV_CHAT_STORE_ASYNC=1` (off when not set), a finished chat is first
  copied inside RAM and then written to the drive, so the other chats do not stand still during the write. The
  copy takes at most 1 GiB and at most a quarter of the free RAM; a larger chat is written as before. The other
  chats still wait while the copy is made. Where graphics card and processor share the work, that was most of
  the wait in our test, so the switch gained little there; on the card alone and on the processor alone the
  wait was clearly shorter with it. On Linux in a container with a memory limit, the free RAM it reads is that
  of the whole PC, not the limit.
- When the store is full, the engine deletes nothing. A chat that does not fit stays in its place until another
  chat needs that place, and is read again when you next go on with it. Nothing fails and no text is lost. To
  make room, close aidevgen and delete files in that folder, or set a larger limit.
- When the limit is smaller than one chat of your chat length, aidevgen says so at the start.
- Where only the processor works, the RAM a chat used is given back once it is on the drive. On Linux this is
  new in v1.2.6, where the chat memory grows with the chat; it was checked there by the engine's own test, not
  with a model. On a graphics card, and with `AIDEV_KV_LAZY=0`, that memory stays taken, but the place is free
  for the next chat.

**A long chat goes on.** When a chat length above 16k is more than your PC can hold where the model runs,
aidevgen holds what fits (at least 16k), and the chat does not end when that memory is full. The engine
forgets the oldest part after the start of the chat (the system prompt and the tool list) and goes on. The
start screen then says how many tokens back the chat is kept word for word, and how long the chat can get.
Nothing is read again, and the chat page or your app still holds the whole text. The start and the newest
part of the chat stay as they are; a detail that stood only in the forgotten part is gone. One reply can be at most as
long as the chat memory; then it ends, as in a full chat. This never happens with `exact`; aidevgen picks
`exact` by itself where an NVIDIA card does the work and `exact` has room for the chat, so choose another
profile there if you want it. With
`--context auto`, or a chat length that fits, nothing is forgotten. How well a long chat goes on after
forgetting was not measured.

`AIDEV_FORGET_RULE` sets what is forgotten first. Not set or `A`: the oldest part, as before. With `B` the
engine counts which parts of the chat the model looks at and forgets first the parts it looked at least; several
separate parts of a chat can then be gone. It only matters when `AIDEV_CHAT_LENGTH` lets a chat get longer than
its chat memory. `B` is new and was tested less than `A`. It is off by default.

**Two chats at once when there is room.** With `--chats auto`, aidevgen takes a second chat place when your PC
has the memory for it and the setup stays as it is, at full speed with both places. Otherwise there is one
place. It never takes more than two. Two chats answered at once are each slower than
one alone. Without `--chats` there is one place, as before, and a number you type always wins.

**An app can ask before a reply is stopped.** See [The chat API in v1.2.6](#the-chat-api-in-v126).

**Your PC is measured by itself.** The first time aidevgen starts a setup, it runs a short speed check before
the chat opens and saves the result on your PC; you can skip it. `--dothemath` then uses the result in place of
its built-in estimate, as it already does after `--benchmark`. A program that starts aidevgen with `--json` gets
this only with `--self-measure`.

The check, and `--benchmark`, also ask for one more short reply without guessed words and keep what a guessed
word costs on your PC, so the first start takes one short reply longer. `aidevgen-log.txt` then has the line
`[aidevgen] guessing: X ms for a token without it, Y ms for a step with it, T words tried and K kept per step`
(X, Y, T and K are numbers), and `aidevgen-measured.txt` gets two more `setup` lines for each measured setup
(with `est_tok_s=0.00`; older versions of aidevgen ignore them). Nothing uses these numbers to change a setup
yet.

### What was tested (v1.2.7)

None of the new card types was run on a real device: no AMD card through ROCm, no Intel card through SYCL or
OpenVINO, no Snapdragon graphics through OpenCL, no Mac, no built-in graphics. The tested downloads are still
Windows x64 and Linux x64, checked on one PC with one NVIDIA RTX 3060. There is no speed figure for any untested
card type.

### What was tested (v1.2.6)

v1.2.6 was tested on one PC (Ryzen 5900X, 64 GB RAM, RTX 3060 12 GB), with stored chats on an SSD. Not
tested: any other graphics card, two cards, the new parts on Linux, stored chats on a drive that is not an
SSD, Mac, a real 4-core PC, a real PC with little RAM. Not measured: how well a long chat goes on after
forgetting, and whether one chat alone is slower when a second place is open. No gain is claimed for `exact`.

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
ships (`AIDEV_KV_LAZY` on Windows and, from v1.2.6, on Linux; not on Mac). `AIDEV_CKPT_KEEP_FIRST` (keeps the saved
state after the system prompt) is on with every `--dld-profile` except `exact`. Set one to `0` to turn it
off.

If you keep saved chats (`--slot-save-path`): a chat file saved by v1.2.4 with `--dld-profile exact`, or with a
`-ctk` / `-ctv` you still type, is loaded and goes on as it did in v1.2.4. One saved with another profile was
kept at 16 bit, and v1.2.5 keeps 4 bit there: the server refuses it with one line that names the options it
needs (`-ctk f16 -ctv f16`), keeps running, and reads the text again. A chat file is also refused, as before,
with another number of guessed words (`--spec-draft-n-max`) than it was saved with.

#### Chats with `llama-server` (v1.2.6)

The commands on this page stay as they are. With `llama-server` started by hand:

- A reply nobody reads ends by itself, as under [Chats](#chats-v126). `AIDEV_UNREAD_GRACE=0` switches that off.
- The header `X-Aidev-Ask` works as in section 3. `AIDEV_ASK=0` makes the server ignore it.
- No chat is stored unless you set `AIDEV_CHAT_STORE_DIR` (the full path of a folder) and
  `AIDEV_CHAT_STORE_MAX_MB` (the limit in MiB) before you start it.
- With `--slot-save-path` no chat is stored: the `/slots` save and restore calls and the store would both manage
  the same chat. The server says "the chat store is off because --slot-save-path is set", and
  `GET /v1/stored-chats` answers `"enabled": false`. `aidevgen` never passes that option.
- A chat goes on past its chat memory only when you set `AIDEV_CHAT_LENGTH`, the number of tokens one chat
  may reach. It has to be more than the chat memory of one place (`-c` divided by `-np`), for example
  `-c 8192 -np 1` with `AIDEV_CHAT_LENGTH=32768`. It is ignored with `--dld-profile exact` and with
  `--context-shift`.
- `AIDEV_KV_GIVE_BACK=0` keeps the RAM of a chat that has left its place.
- `AIDEV_CHAT_STORE_APPEND=1`, `AIDEV_CHAT_STORE_ASYNC=1` and `AIDEV_FORGET_RULE=B` work as under
  [Chats](#chats-v126). Not set, they change nothing.
- `AIDEV_IDX_SCAN4=1` (off when not set) is a faster way to search a very long chat on the processor. It picks
  exactly the same parts of the chat, so replies do not change. It is used only when no graphics card takes part,
  and only from a chat memory of 524,288 tokens per chat on; `AIDEV_IDX_SCAN4_MIN` sets that number of tokens.
  It pays for chats from about 525,000 tokens on; that was timed in a bench on real chat data, not inside the
  engine, and a shorter chat in a chat memory that large gets slightly slower with it.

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
  number applies to another; `fast`/`faster` give more speed with every step and have short tests
  behind them, not a full accuracy test; `turbo`/`turbo_plus` are experimental (see
  [Pick a profile](#pick-a-profile)); `extra_fast` is known broken (loops) on every model, a generic engine bug.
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

On Windows, before v1.2.6, this low-memory setup could run much slower than it had to, because Windows
threw the engine's memory out each time the engine asked for more room. From v1.2.6 the engine asks in a way
that avoids this; `AIDEV_WS_KEEP_MAX=0` brings the old behaviour back.

From v1.2.6 aidevgen also switches on three repairs of reading ahead from the drive in this setup
(`AIDEV_RAM_TIER_IDS`, `AIDEV_EXPERT_PREFETCH_REUSE`, `AIDEV_EXPERT_PREFETCH_LIST`). On Windows, with RAM held on
a 64 GB PC so that 7 to 9 GB stayed available, the model answered clearly faster with them and read about half
as much from the drive; with enough RAM they change nothing that matters. Not measured on a real small PC or on
a drive that is not an NVMe SSD. Set the three to `0` before you start to switch them off. `llama-server`
started by hand leaves them off unless you set them to `1`, and so does the older `--force cpu-lowram`, which
starts this setup as it did before.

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
  it; from v1.2.7 aidevgen still does not pick it by itself, but you can ask for it, untested). Hand-run with Durian: **1.3-3.6 tok/s plain**, improving to **2.1 tok/s** with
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

To benchmark your machine's performance, run `aidevgen --benchmark`. Results are written to `aidevgen-benchmark.txt` next to `aidevgen-log.txt`. Send that file with any performance report. From v1.2.5 the result is also saved on your PC, and `--dothemath` uses it. From v1.2.6 it also asks for one more short reply without guessed words (see [Chats](#chats-v126)).

**Thread count:** use `--threads N` to override the default thread count (the launcher picks physical core count automatically; from v1.2.6 never more threads than the PC or the container has logical processors).

**Low-memory testing:** the older name `--force cpu-lowram` still works. It starts Kiwi on the processor in the low-memory setup, whatever RAM the PC has. It cannot be combined with a model, a place or a profile. It does not switch on the three read-ahead repairs of v1.2.6; set `AIDEV_RAM_TIER_IDS=1`, `AIDEV_EXPERT_PREFETCH_REUSE=1` and `AIDEV_EXPERT_PREFETCH_LIST=1` before you start to test with them.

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

### The chat API in v1.2.6

Nothing old changes: a program written for v1.2.4 needs no change. What is new is only used by a program that
asks for it. A server older than v1.2.6 ignores the new header and answers the new addresses with 404.

**Stop a reply.** Close the connection of that request. If you sent the header `X-Conversation-Id`, the reply
lives on the server, so also send `DELETE /v1/stream?conv_id=ID`. Send that header only with a streamed chat
reply you may come back to, not with a title or a summary.

**Ask before a chat is stopped.** Send the header `X-Aidev-Ask: 1` with a chat request. When every chat place
is busy with a reply that is being read, the server answers at once (the values are made up):

```
HTTP 409
{"error":{"code":409,"type":"place_taken_error",
  "message":"Every chat place is busy with a reply that is still being read.",
  "places":1,"waiting":0,
  "busy":[{"place":0,"id":"chatcmpl-9aXk2","conv_id":"c81f0b6e","stream":true,"phase":"writing",
           "tokens_written":812,"seconds_running":41.5,"max_tokens":-1}]}}
```

`phase` is `reading` (the chat is still being read in) or `writing`. `max_tokens` -1 means no limit. No text
of the other chat is in the answer. Ask your user "stop that chat and start this one?". On yes, stop that
reply (find it by `conv_id`, or by the `id` its pieces carry) and send your request again. On no, send it
without the header, so that it waits, or do not send it. Some client libraries send a request that got a 409
again by themselves; set their retries to 0 for requests with the header. A request without the header never
gets this answer. It waits, as before.

**Stored chats.**

```
GET    /v1/stored-chats
DELETE /v1/stored-chats?key=KEY          or          DELETE /v1/stored-chats?conv_id=ID
```

`GET` answers like this (words in capitals stand for values):

```
{"enabled":true,"folder":FOLDER,"limit_bytes":N,"used_bytes":N,"drive_free_bytes":N,"full":false,"not_stored":0,
 "chats":[{"key":KEY,"conv_id":ID,"tokens":N,"bytes":N,"stored":SECONDS,"last_used":SECONDS,"in_place":false}]}
```

`enabled` is false when there is no store. `full` says that the last chat could not be stored for lack of
room, and `not_stored` counts such chats since the start. The list begins with the chat used longest ago.
`stored` and `last_used` are seconds since 1970. `DELETE` answers 204 when the chat's file is deleted, 404
when no stored chat has that key or id, 400 when you give neither or both, and 500 when the file could not be
deleted. Deleting loses no text: your
program has the chat, and it is read again when its next message comes. While the store is full, every reply
to a request with `X-Aidev-Ask: 1` carries the header `X-Aidev-Store: full`; then ask your user to delete the
memory of a chat or to make room on the drive. `Access-Control-Expose-Headers: X-Aidev-Store` is sent with it,
so that a web page of another address can read it too.

**Forgotten tokens.** When a chat goes on by forgetting, `timings` of a reply and `/slots` report
`forgotten_tokens`. Your program does nothing new: it keeps sending the whole chat.

**A reply without guessed words.** The engine normally guesses a few words ahead and keeps the right ones.
With `"aidev_no_guess": true` in a request to `/completion` or `/v1/chat/completions`, that one reply is written
without guessed words, and its `timings` have no `draft_n` and `draft_n_accepted`. The next request guesses
again. `/v1/messages` ignores the field. Use it to see what guessing gains on your PC, or for a reply at the
plain speed. Without the field nothing changes.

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
- `--chats auto` (v1.2.6): a second chat place when the PC has the memory for it.
- `--chat-store FOLDER` or `off`, and `--chat-store-size SIZE` (v1.2.6): where finished chats are kept, and
  how much room they may take. Left out, they are kept in a folder `chats` in that model's folder of the Hugging
  Face cache; the `ready` event gives the full path.
- `--self-measure` (v1.2.6): let aidevgen run its short speed check the first time it starts a setup, as it does
  for a person. The check runs before the `ready` line, so `ready` comes a little later that once. It adds no
  new event and no `speed` lines for the test's own replies.
- `--library NAME` (v1.2.7): only the cards of one card library (see
  [Other card types](#other-card-types-v127)).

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

From v1.2.6 `ready` has two more fields after `chat_bits`: `chat_store` (the full path of the folder for
stored chats, empty text when off) and `chat_store_limit_gb` (a number). With `--chats auto`, `chats` says how
many places there are. There is no new event, error code or warning code.

From v1.2.6 on Linux, inside a container with a memory or CPU limit, PC shows the limit in `ram_gb` and
`cores` and has two more fields, `ram_host_gb` and `cores_host`, for the PC around the container. Without a
limit these two fields are not there. `longest_chat` can be lower than `context`: the chat then goes on by
forgetting, as described above.

From v1.2.7 the launcher can also use other card types (see [Other card types](#other-card-types-v127); none of
them was run on a real device). Four new fields tell your program about them. Each is written only where it says
something:

| Field | Where | When it is written | When it is absent |
|---|---|---|---|
| `shared_memory` (`true` or `false`) | At the end of a card in `cards` | On every card of the list, when the list holds at least one card of an untested type | It is `false` |
| `tested` (`true` or `false`) | At the end of a card in `cards` | As `shared_memory` | It is `true` |
| `untested_card` (`true` or `false`) | At the end of a SETUP | On a setup that uses an untested card type or a card that shares the memory. In `choices`, on every setup as soon as one setup has them | It is `false` |
| `shared_card` (`true` or `false`) | At the end of a SETUP | As `untested_card` | It is `false` |

- On a PC without such a card the output is the same as in v1.2.6, byte for byte.
- On a PC with built-in graphics or a card of another library, `cards` holds more entries than before and the
  `choices` list holds more setups, at its end. Do not expect one card or a fixed number of setups.
- `backend` of a card can also be `ROCm`, `SYCL`, `Metal`, `OpenCL` or `OpenVINO`.
- `tested` `true` means a kind of card that v1.2.6 already used (NVIDIA through CUDA, or a card with its own memory
  through Vulkan). It does not mean that we ran your card: AMD and Intel cards were not tried by us.
- `speed_estimate` is `0.0` for a setup on an untested card type that this PC has not measured, and the `command`
  of such a setup ends with `--library NAME`.
- No event, field or exit code was renamed or removed. A wrong `--library` name ends with exit code 2, like every
  wrong option value: "--library needs cuda, vulkan, rocm, sycl, metal, opencl or openvino." `--library` cannot be
  used together with the older `--force`.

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
  it was written. aidevgen keeps running: start a new chat. From v1.2.6, with a profile other than `exact`, a
  chat longer than its chat memory goes on by forgetting and is full only at the chat length.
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
| A reply stopped after you closed its page or app (v1.2.6) | A reply nobody reads is ended after about 30 seconds | Keep the page or app open while it writes, or set `AIDEV_UNREAD_GRACE=0` before you start |
| Finished chats are no longer stored (v1.2.6) | The store has reached its limit, or the drive has no room | Delete files in the `chats` folder while aidevgen is not running, or set a larger `--chat-store-size` |
| The model no longer knows a detail from far back in a long chat (v1.2.6) | The chat is longer than its chat memory, and the oldest part was forgotten | Give the detail again, or use `--context auto` or `--profile exact` |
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
