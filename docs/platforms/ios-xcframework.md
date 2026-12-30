# llama.xcframework for iPhone and iPad apps (library only)

This page is for app developers. It is about one **preview** file: the library `llama.xcframework`, made from
the source of the aidevgen engine, a free local LLM engine built on llama.cpp. It is a library only. There is
no app and no launcher. An automatic build compiled it. **It was not started on any build machine and has not
yet been run on a phone or tablet, so you may be the first.** We ourselves have run only the Windows x64
download (on one PC) and the Linux x64 download (processor only, in an Ubuntu 22.04 container). If you build
iPhone or iPad apps, please try it and tell us what happened, also when it simply works.

## What to download

| File | What it is for |
|---|---|
| `aidevgen-1.2.7-ios-xcframework-LIBRARY-ONLY-PREVIEW.zip` | `llama.xcframework` for iPhone and iPad apps |

It is on the
[v1.2.7 release page](https://github.com/aiddevgen-dev/aidevgen-engine/releases/tag/v1.2.7).

The zip holds:

- `llama.xcframework`
- `NEEDS.txt`
- `LICENSE`, `NOTICE` and the folder `licenses`

It does not hold an app, a server, command line programs or a model.

## Before you start

- iOS or iPadOS 16.4 or newer.
- A 64-bit ARM device.
- Xcode, to put the library into an app.
- The simulator is not included, so plan to try it on a real device.
- A model file for your app. The models that this engine is tuned for are at
  [huggingface.co/aidevgen](https://huggingface.co/aidevgen). The smallest one is about 17 GB.

**Conditions of use.** The engine is free for any use, also commercial, with no revenue cap and never any
payment, on two conditions. Show "Powered by AIDevGen" in products or distributions that use it. If your
organization's annual revenue is above USD 100,000 and you use it commercially, register for free; you can
write to hello@aidevgen.org. The full text is under [License](../../README.md#license).

## Start it

There is nothing to start on its own, and there are no commands. Put the library into your app:

1. Download the zip and extract it.
2. In Xcode, add `llama.xcframework` to your app.
3. Choose "Embed and Sign".
4. Build your app and run it on an iPhone or iPad.

The `aidevgen` launcher and its options, such as `--library` or `--dothemath`, are not part of this file.

## Limits we know of

- The library was compiled only. It has never run.
- No simulator build is included.
- No launcher, no server and no chat page come with it.
- We do not say whether it uses the graphics of the device: we have not run it.
- The models are large. We have not tried one on a phone or tablet, and we promise no speed there.
- No speed figure is published for iPhone or iPad. What we measured on our own PC is under
  [Measured speed](../../README.md#highlights).

## Tell us what happened

Open the [issue forms](https://github.com/aiddevgen-dev/aidevgen-engine/issues/new/choose) and choose
"I tried a preview build". Please tell us:

- your device and its RAM
- the iOS or iPadOS version, and the Xcode version you used
- the file you downloaded
- whether your app built, started and could load a model
- whether the graphics of the device were used, if you can tell
- the messages you saw, as exact text

There is no `aidevgen-log.txt` here, because there is no launcher. If your app has its own log, the lines about
loading the model help. Remove what you do not want to share. A report is welcome also when it simply works.
Every report moves a build from "preview" to "tested".

See also the [preview builds](../../README.md#preview-builds-for-other-systems) for other systems.

Want this set up on your own hardware, or built into your product? aidevgen builds private AI and on-premise AI deployments: [get in touch](https://aidevgen.org/getintouch/).
