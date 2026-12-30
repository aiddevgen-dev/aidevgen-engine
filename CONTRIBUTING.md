# Contributing

Thank you for your interest in the aidevgen engine.

## Tell us what happened

Issues are open, and we read every one. Pick a form on the
[new issue page](https://github.com/aiddevgen-dev/aidevgen-engine/issues/new/choose):

- **Something does not start or is wrong.** The form asks for the version, the download you used and
  `aidevgen-log.txt`.
- **You tried a preview build** (Mac, Windows on ARM, Linux on ARM, AMD ROCm, Intel SYCL or OpenVINO, Android
  and others). Say what happened, also when it simply works. These packages have not been run on a real device
  of their kind yet, so your report may be the first for your device.
- **It runs on your PC.** Tell us the hardware, the model and the profile you use, and how it goes.

A security problem is reported privately: see [SECURITY.md](SECURITY.md). For paid set-up and support, see
[SUPPORT.md](.github/SUPPORT.md).

## Changes to the code

We are not reviewing external pull requests yet. If you have a fix or an idea, please describe it in an issue
first, or reach us at **hello@aidevgen.org** or [aidevgen.org/getintouch](https://aidevgen.org/getintouch/).

## Ground rules for changes

- Build instructions are in [README.md](README.md) and [docs/build-portable.md](docs/build-portable.md).
- Every optimization stays behind its own `AIDEV_*` environment flag, default off.
- Any change that touches the math must be verified for identical output against the unflagged path before
  it ships.
- Commits carry no AI-attribution trailers and no wording that presents the engine under any
  license other than the AIDevGen Community License; see [LICENSE](LICENSE).
