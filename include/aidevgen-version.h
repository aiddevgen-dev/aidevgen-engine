#pragma once

// The aidevgen release tag this binary was built from (e.g. "1.2.1"), distinct from llama.cpp's
// own upstream build-number/version scheme (LLAMA_VERSION, printed by llama_print_build_info --
// that's llama.cpp's internal numbering, not this project's release tag, and the two have been
// confused by at least one real outside tester).
//
// Set at build time via the build script's AIDEV_RELEASE_VERSION env var (see
// engine/tools/build.bat), which passes a bare, unquoted token as AIDEVGEN_VERSION_RAW (e.g.
// -DAIDEVGEN_VERSION_RAW=1.2.1) -- no embedded quotes need to survive batch/cmake/compiler
// command-line parsing. Falls back to "dev" for any build that doesn't set it (e.g. ad-hoc dev
// builds), so this is purely additive -- no existing build invocation needs to change.
#ifndef AIDEVGEN_VERSION_RAW
#define AIDEVGEN_VERSION "dev"
#else
#define AIDEVGEN_VERSION_STR2(x) #x
#define AIDEVGEN_VERSION_STR(x) AIDEVGEN_VERSION_STR2(x)
// hotfix releases of the same number add a suffix here; set it back to "" for the next number
#define AIDEVGEN_VERSION_SUFFIX "prod"
#define AIDEVGEN_VERSION AIDEVGEN_VERSION_STR(AIDEVGEN_VERSION_RAW) AIDEVGEN_VERSION_SUFFIX
#endif
