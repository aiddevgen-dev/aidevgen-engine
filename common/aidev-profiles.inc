// aidevgen: the DLD profiles as the launcher shows them, quality order, exact first. ONE row per line.
// the engine's own table is common/dld-profiles.cpp; tests/test-dld-profiles.cpp checks that every row here
// has the same name, experts per layer and CPU speed-up setting as the engine's row.
//
// AIDEV_PROFILE(name, experts, cpu_step, offered, warn, shown_as, chat_bits)
//   warn: 0 none, 1 small quality cost, 2 no passed quality check, 3 known broken
//   chat_bits (v1.2.5): precision of the chat memory, 16 for exact (the reference), 4 for every other profile
AIDEV_PROFILE("exact", 8, false, true, 0, "identical output", 16)
AIDEV_PROFILE("exact_fast", 8, true, true, 0, "exact's settings with the speed-ups and the small chat memory: replies can differ in wording", 4)
AIDEV_PROFILE("high", 6, true, true, 1, "small quality cost", 4)
AIDEV_PROFILE("balanced", 5, true, true, 1, "small quality cost", 4)
AIDEV_PROFILE("fast", 4, true, true, 2, "no passed quality check", 4)
AIDEV_PROFILE("faster", 3, true, true, 2, "no passed quality check", 4)
AIDEV_PROFILE("turbo", 2, true, true, 2, "no passed quality check", 4)
AIDEV_PROFILE("turbo_plus", 2, true, true, 2, "no passed quality check, expect some degraded replies", 4)
AIDEV_PROFILE("extra_fast", 2, true, false, 3, "known broken", 4)
