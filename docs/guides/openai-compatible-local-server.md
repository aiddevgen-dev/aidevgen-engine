# An OpenAI-compatible local server for your own programs

This page is for developers whose program or product talks to a model on the user's own machine. The aidevgen
engine is free, built on llama.cpp, and its `llama-server` serves an OpenAI-compatible API. We have run the
engine on one Windows 10 PC (Ryzen 9 5900X, RTX 3060 12 GB, 64 GB RAM), and the Linux download on the
processor only, in an Ubuntu 22.04 container. We have not run it on other real hardware.

## What to download

From the [newest release](https://github.com/aiddevgen-dev/aidevgen-engine/releases/latest):
`aidevgen-windows-x64.zip` (Windows 10 or 11, 64-bit) or `aidevgen-linux-x64.tar.gz` (Linux 64-bit, glibc
2.35+). Each holds the launcher `aidevgen` and the engine `llama-server`. The model is fetched at the first
start.

## Before you start

- At least 40 GB of free disk space, and an internet connection for the first model download.
- With a graphics card: its normal driver.
- To start aidevgen from your program: aidevgen v1.2.4 or newer.

## Start it

By hand: double-click `aidevgen.exe`, or run `./aidevgen` on Linux, and press Enter. The API and a chat page
are then at `http://127.0.0.1:8080`, or at the next free port.

From your program, for example:

```
aidevgen --model kiwi --where cpu --port 8090 --no-browser --json
```

In Windows PowerShell write `.\aidevgen`, and on Linux `./aidevgen`. Kiwi is experimental and has lower
quality; put another [model name](../guides/best-local-llm-for-your-pc.md) there if you need one.

## Send a first request with curl

This is the example from the usage guide:

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d "{\"messages\":[{\"role\":\"user\",\"content\":\"Explain speculative decoding in two sentences.\"}]}"
```

The quoting is for a Windows command prompt (cmd) or a Linux shell. If you started on another port, change
the port in the address.

## Base URL, port and who can connect

From non-browser OpenAI-compatible clients (curl, SDKs), point the base URL at `http://127.0.0.1:8080`, or at
the port that was taken. Browser pages on other sites are blocked on purpose. For one-off prompts without a
server, use `llama-cli` with the same model options and `-p "your prompt"`.

## The options --json, --no-browser and --port

- `--json`: standard output carries only JSON, one object per line, in plain ASCII. There is no screen, no
  question, no "Press Enter" and no browser. The log file is written as always.
- `--no-browser`: the chat page is not opened. `AIDEVGEN_NO_BROWSER=1` does the same.
- `--port N`: the port for the chat API, from 1024 to 65535. If it is taken, aidevgen reports an error and
  stops with exit code 6. Without `--port`, the first free port from 8080 to 8089 is used.

## Read the JSON events: wait for "ready"

Some of the lines, with example values from the usage guide. Words in capitals stand for values, and the text
after a closing brace is a note. `ready` is one line; it is wrapped here:

```
{"event":"download","model":"kiwi","bytes_left":21155090688}  only when the model is not on the drive yet
{"event":"starting","model":"kiwi","port":8080}
{"event":"ready","url":"http://127.0.0.1:8080","api":"http://127.0.0.1:8080/v1","model":"kiwi","where":"cpu",
 "profile":"balanced","context":8192,"chats":1}
{"event":"error","code":CODE,"message":"one plain sentence"}
{"event":"stopped","exit_code":0}                             always the last line
```

Wait for `ready`; its `api` field is the address for your client. New fields may be added later, and none
will be renamed. The exit codes are fixed. All events, fields and codes are in
[Using aidevgen from another program](../usage.md#using-aidevgen-from-another-program-needs-v124).

## Stop a reply, stored chats and other v1.2.6 additions

A program written for v1.2.4 needs no change. New, for programs that ask for it:

- Stop a reply by closing the connection of that request. If you sent the header `X-Conversation-Id`, also
  send `DELETE /v1/stream?conv_id=ID`.
- Send the header `X-Aidev-Ask: 1`. When every chat place is busy with a reply that is being read, the server
  answers at once with HTTP 409, so you can ask your user before a chat is stopped. Some client libraries send
  such a request again by themselves; set their retries to 0 for requests with this header.
- `GET /v1/stored-chats` lists stored chats. `DELETE /v1/stored-chats?key=KEY` deletes one.
- With `"aidev_no_guess": true`, one reply is written without guessed words.
- A reply that nobody reads is ended by the engine. `AIDEV_UNREAD_GRACE=0` switches that off.

Details are in [The chat API in v1.2.6](../usage.md#3-talk-to-it).

## Can I use it in a commercial product? The license

The aidevgen engine is released under the AIDevGen Community License, Version 1.0. Free for any use including
commercial, with no revenue cap and never any payment, on two conditions: display "Powered by AIDevGen" in
products or distributions that use it, and, if your organization's annual revenue is above USD 100,000 and
you use it commercially, register for free at [aidevgen.org/getintouch](https://aidevgen.org/getintouch/) or
hello@aidevgen.org.

Upstream llama.cpp and the other third-party components keep their own original licenses. See
[License](../../README.md#license).

## Limits we know of

- Only one aidevgen runs at a time for each user. If you start another one, it reports an error and stops.
- If your program ends aidevgen by force, there is no last `stopped` line.
- Without `--json`, aidevgen waits for Enter after an error. Pass `--json` whenever a program starts it.
- A server older than v1.2.6 ignores `X-Aidev-Ask` and answers the stored-chat addresses with 404.
- We have measured speed on one PC only. Measure yours with `aidevgen --benchmark`.

## Tell us what happened

Use the [issue forms](https://github.com/aiddevgen-dev/aidevgen-engine/issues/new/choose). A report is
welcome also when it simply works: say which client or SDK you use.

Want this set up on your own hardware, or built into your product? aidevgen builds private AI and on-premise AI deployments: [get in touch](https://aidevgen.org/getintouch/).
