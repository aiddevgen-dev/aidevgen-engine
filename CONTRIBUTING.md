# Contributing

Thank you for your interest in the aidevgen engine.

During the initial publish we are not yet reviewing external pull requests or issues. To report a problem,
ask a question, or discuss a contribution, reach us at **hello@aidevgen.org** or
[aidevgen.org/getintouch](https://aidevgen.org/getintouch/). This will open up once the launch settles.

## Ground rules for changes

- Build instructions are in [README.md](README.md) and [docs/build-portable.md](docs/build-portable.md).
- Every optimization stays behind its own `AIDEV_*` environment flag, default off.
- Any change that touches the math must be verified for identical output against the unflagged path before
  it ships; the measurement method is documented in
  [aidevgen-findings](https://github.com/aiddevgen-dev/aidevgen-findings).
- Commits carry no AI-attribution trailers and no wording that presents the engine under any
  license other than the AIDevGen Community License; see [LICENSE](LICENSE).
