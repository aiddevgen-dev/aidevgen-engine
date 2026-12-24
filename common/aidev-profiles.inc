// aidevgen: the DLD profiles as the launcher shows them, quality order, exact first. ONE row per line.
// the engine's own table is common/dld-profiles.cpp; tests/test-dld-profiles.cpp checks that every row here
// has the same name, experts per layer and CPU speed-up setting as the engine's row.
//
// AIDEV_PROFILE(name, experts, cpu_step, offered, warn, shown_as)
//   warn: 0 none, 1 small quality cost, 2 no passed quality check, 3 known broken
AIDEV_PROFILE("exact", 8, false, true, 0, "identical output")
AIDEV_PROFILE("exact_fast", 8, true, true, 0, "exact's settings with the CPU speed-up: same replies in every test so far, not guaranteed")
AIDEV_PROFILE("high", 6, true, true, 1, "small quality cost")
AIDEV_PROFILE("balanced", 5, true, true, 1, "small quality cost")
AIDEV_PROFILE("fast", 4, true, true, 2, "no passed quality check")
AIDEV_PROFILE("faster", 3, true, true, 2, "no passed quality check")
AIDEV_PROFILE("turbo", 2, true, true, 2, "no passed quality check")
AIDEV_PROFILE("turbo_plus", 2, true, true, 2, "no passed quality check, expect some degraded replies")
AIDEV_PROFILE("extra_fast", 2, true, false, 3, "known broken")
