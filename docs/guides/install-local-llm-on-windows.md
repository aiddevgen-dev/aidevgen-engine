# Install a local LLM on Windows 10 or 11, step by step

This page shows how to put a local LLM on a Windows PC: the model Qwen4-35B-A3B, the aidevgen engine (free,
built on llama.cpp) and a chat page in your browser. We have run this Windows download on one PC with
Windows 10 (Ryzen 9 5900X, RTX 3060 12 GB, 64 GB RAM). We have not run it on Windows 11, or on a PC with an
AMD or Intel graphics card.

## What to download

Get `aidevgen-windows-x64.zip` from the
[newest release](https://github.com/aiddevgen-dev/aidevgen-engine/releases/latest). It is for Windows 10 and
11, 64-bit. The same file holds what is needed for the processor, for NVIDIA cards and for AMD or Intel
cards. `SHA256SUMS.txt`, inside the download and on the release page, holds the checksums.

Windows on ARM needs another file: `aidevgen-1.2.7-windows-arm64-PREVIEW.zip` on the
[v1.2.7 release page](https://github.com/aiddevgen-dev/aidevgen-engine/releases/tag/v1.2.7). That preview
package has not yet been run on a real device. If you own such a PC, please try it and tell us what happened,
also when it simply works.

## Before you start

- At least 40 GB of free disk space on the drive where the model is saved (see below).
- An internet connection for the first model download.
- NVIDIA card: the normal NVIDIA graphics driver is installed.
- AMD or Intel card: the normal graphics driver is installed. On Windows it already provides the Vulkan
  runtime that aidevgen needs.

There is nothing else to install.

## Start it

1. Download `aidevgen-windows-x64.zip`.
2. Right-click the zip and choose "Extract All".
3. Open the extracted folder and double-click `aidevgen.exe`.
4. The launcher shows the setup it picked for your PC. Press Enter to start it.
5. Chat in the page that opens in your browser.

## "Windows protected your PC": what to do

The first time, Windows will likely show a blue "Windows protected your PC" screen. That is normal for a new,
unsigned program, not a sign that anything is wrong. Click "More info", then "Run anyway".

On some Windows 11 PCs, a stricter setting called Smart App Control may block the program completely instead,
with no "Run anyway" option. The file `README-FIRST.txt`, included in the download, says what that means.

## What happens at the first start

1. A window opens and names the hardware it found. Keep it open: closing it stops the AI.
2. It shows the setup it picked. The keys are M (which model), W (where it runs), P (quality against speed),
   C (how much of a chat it remembers), D (every choice), H (help) and Q (quit).
3. It downloads the model, once: about 34 GB for Mango, 31 GB for Cherry, 27 GB for Durian, 21 GB for Kiwi or
   17 GB for Ternberry. Later starts use the saved copy.
4. From v1.2.6 a short speed check runs before the chat opens. You can skip it.
5. Your browser opens the chat page at `http://127.0.0.1:8080`, or at the next free port up to 8089.

Not sure which model you want? See [which model fits your PC](../guides/best-local-llm-for-your-pc.md).

## How to run it from PowerShell

Open a terminal in the extracted folder. In PowerShell, write `.\aidevgen`:

```powershell
.\aidevgen --help
.\aidevgen --dothemath
.\aidevgen --model mango
```

`--help` lists the options. `--dothemath` shows every choice for your PC. `--model mango` starts that model
at once.

## Where is the model stored, and how to free the space

The model is not in the aidevgen folder. It is in the Hugging Face cache:

```
%USERPROFILE%\.cache\huggingface\hub
```

It is somewhere else when `LLAMA_CACHE` or `HF_HOME` is set. Deleting the aidevgen folder does **not** delete
the model. To free the space, delete the model's own folder in that cache.

From v1.2.6 your finished chats are also kept there, in a folder `chats` in that model's folder. Deleting the
model's folder deletes them too. `--chat-store off` keeps none.

## If something goes wrong

The file `aidevgen-log.txt`, saved next to the launcher, says what aidevgen picked.

| Message | What to do |
|---|---|
| Not enough room on the drive | Free space on that drive, or pick a smaller model |
| The AI engine ran out of free memory while it was starting | Close other programs, or restart your computer, then open aidevgen again |
| No internet connection / the download failed | Check your connection and start aidevgen again. The download resumes |
| Another program is using the ports or the model | Close other AI programs and start again |

The full list is in [If something goes wrong](../usage.md#4-if-something-goes-wrong).

## How to update to a new version

Download the newest release and extract it to a new folder. The models stay in the cache, so the new version
finds them there. `llama-server.exe --version` shows which version you have.

## Is it safe to run?

The download makes no network calls you did not ask for. It talks to Hugging Face to fetch the model the
first time, and to your own browser to show the chat page. Your chats stay on your PC. More under
[Is this safe to run?](../../README.md#is-this-safe-to-run)

## Limits we know of

- We have run it on one Windows 10 PC only.
- The program is not signed yet. Smart App Control may block it.
- Two or more graphics cards were not tested.
- Windows Subsystem for Linux (WSL2) was not tested. Use the Windows download.
- A PC with 16 GB of RAM and a small page file of fixed size may fail to start a setup that aidevgen calls
  full speed. This is not confirmed on such a PC.

## Tell us what happened

Use the [issue forms](https://github.com/aiddevgen-dev/aidevgen-engine/issues/new/choose). A report is
welcome also when it simply works: choose "It runs on my PC". If something fails, choose "Something does not
start or is wrong" and add `aidevgen-log.txt`.

Want this set up on your own hardware, or built into your product? aidevgen builds private AI and on-premise AI deployments: [get in touch](https://aidevgen.org/getintouch/).
