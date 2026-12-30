# A self-hosted LLM on a home server or a machine without a desktop

This page is for running Qwen4-35B-A3B on a home server or another headless machine with the aidevgen engine,
which is free and built on llama.cpp. For servers we have run only the Linux download, on the processor, in an
Ubuntu 22.04 container. We have not run it on a real server, or with a graphics card on a headless machine.

## What to download

Get `aidevgen-linux-x64.tar.gz` from the
[newest release](https://github.com/aiddevgen-dev/aidevgen-engine/releases/latest). A Windows machine takes
`aidevgen-windows-x64.zip`. It is the same download that a desktop PC uses.

For a Linux server with an ARM processor there is a preview package,
`aidevgen-1.2.7-linux-arm64-PREVIEW.tar.gz`, on the
[v1.2.7 release page](https://github.com/aiddevgen-dev/aidevgen-engine/releases/tag/v1.2.7). It was made on
Ubuntu 24.04 and needs a system of that age or newer. It has not yet been run on a real device. If you own
such a server, please try it and tell us what happened, also when it simply works.

## Before you start

- Linux, 64-bit, with glibc 2.35+: Ubuntu 22.04 or newer, or an equivalent distribution. On older Linux the
  download does not start; [build from source](../usage.md#5-building-from-source) there.
- At least 40 GB of free disk space, and an internet connection for the first model download.
- With an NVIDIA card: NVIDIA's proprietary driver. With an AMD or Intel card: the Vulkan loader and the Mesa
  Vulkan driver (on Ubuntu and Debian `libvulkan1` and `mesa-vulkan-drivers`).

## Start it

```sh
tar -xzf aidevgen-linux-x64.tar.gz
cd aidevgen
```

Then take one of two ways. The first is the launcher:

```sh
./aidevgen --model mango --no-browser
```

`--model` starts that model at once, with no questions. `--no-browser` does not open the chat page. Closing the
terminal window of the launcher stops the AI.

The other way is to start `llama-server` yourself. Save this as `run-cpu.sh` in the aidevgen folder, run
`chmod +x run-cpu.sh`, then run it:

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

- Set `-t` to the number of physical cores of your processor.
- With less than about 40 GB of RAM, add `--cache-ram 0`.
- `-hf` downloads the model into the same Hugging Face cache that the launcher uses.

Commands for NVIDIA and for Vulkan cards are in
[part 2 of the usage guide](../usage.md#2-the-fastest-way-to-run-llama-server-yourself).

## Who can reach the server: address and browser pages

- The launcher serves its API and chat page at `http://127.0.0.1:8080`, or at the next free port up to 8089.
- The launcher starts the server with `--host 127.0.0.1`, and the command above does the same: the server
  answers on this machine only and is not reachable from the network.
- With no API key set, a malicious page open in the same browser could read responses. The command uses
  `--cors-origins localhost`, which closes this.
- Browser pages on other sites are blocked on purpose. Point non-browser clients (curl, SDKs) at
  `http://127.0.0.1:8080`.
- `--api-key` adds extra protection, if you want it.
- Reaching the server from another machine is not covered here: we have not tested it.

For programs that talk to it, see the
[OpenAI-compatible server page](../guides/openai-compatible-local-server.md).

## Are chats stored on the server?

With `aidevgen`, yes: from v1.2.6 finished chats are kept in a folder `chats` in that model's folder of the
Hugging Face cache. The files hold what was written in the chats, and nothing deletes them by itself, also not
when you delete a chat in the chat page. Treat the folder like the chats themselves. To keep none:

```sh
./aidevgen --model mango --no-browser --chat-store off
```

`--chat-store FOLDER` names another folder, and `--chat-store-size 20g` sets a limit. A `llama-server` that
you start yourself stores no chats unless you set `AIDEV_CHAT_STORE_DIR` and `AIDEV_CHAT_STORE_MAX_MB`.

The download talks to Hugging Face to fetch the model the first time, and to your own browser to show the chat
page. Nothing else.

## In a container, or with two processors

- From v1.2.6, inside a Linux container with a memory or CPU limit, aidevgen plans with the limit. This was
  checked in Docker on one PC.
- Linux machines with two processors are handled automatically since v1.2.3. `AIDEV_AUTO_NUMA=0` turns that
  off. It was tried in a simulated two-node virtual machine only, not on real hardware of that kind.

## Limits we know of

- The Linux download has no speed measurements.
- If Linux ends the engine because memory ran out, aidevgen says so. With `llama-server` alone the shell shows
  only `Killed`.
- Only one aidevgen runs at a time for each user.
- Two or more graphics cards were not tested.

Measure your machine with `./aidevgen --benchmark`. What we measured on our PC is under
[Measured speed](../../README.md#highlights).

## Tell us what happened

Use the [issue forms](https://github.com/aiddevgen-dev/aidevgen-engine/issues/new/choose). A report is
welcome also when it simply works: choose "It runs on my PC" and describe your server.

Want this set up on your own hardware, or built into your product? aidevgen builds private AI and on-premise AI deployments: [get in touch](https://aidevgen.org/getintouch/).
