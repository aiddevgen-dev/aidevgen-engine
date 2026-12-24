// aidevgen: the model table. one row per model, in menu order. a new model = one new row here.
// read by C++ (common/aidev-plan-tables.cpp) and by the release tools (tools_publish/*.py parse these rows),
// so keep ONE row per line and plain literals only.
//
// the sizes (file_bytes and the five *_mib columns) are written by tools_publish/model_sizes.py from the
// headers of the published files; do not type them by hand.
//
//   auto_pick: false = started only when asked for by name (Durian: uncensored), never recommended by itself
// AIDEV_MODEL(id, name, hf_repo, hf_file, helper_file, file_bytes, every_word_mib, experts_mib, guess_experts_mib, word_table_mib, lookup_table_mib, kind, kl_exact, kl_balanced, auto_pick)
AIDEV_MODEL(mango, "Mango", "aidevgen/Mango-Qwen4-35B-A3B-GGUF", "Mango-Qwen4-35B-A3B-00001-of-00002.gguf", "mtphead-Qwen4-35B-A3B-Q5_K.gguf", 34097410304, 1444, 19216, 528, 334, 10987, "", "0.099", "0.195", true)
AIDEV_MODEL(cherry, "Cherry", "aidevgen/Cherry-Qwen4-35B-A3B-GPU-GGUF", "Cherry-Qwen4-35B-A3B-00001-of-00002.gguf", "mtphead-Qwen4-35B-A3B-Q5_K.gguf", 31141277952, 2481, 15360, 528, 334, 10987, "", "0.092", "0.186", true)
AIDEV_MODEL(kiwi, "Kiwi", "aidevgen/Kiwi-Qwen4-35B-A3B-1bit-GGUF", "Kiwi-Qwen4-35B-A3B-00001-of-00002.gguf", "mtphead-Qwen4-35B-A3B_Q4_K.gguf", 21155090688, 1418, 7056, 432, 273, 10987, "1-bit", "0.302", "0.343", true)
AIDEV_MODEL(durian, "Durian", "aidevgen/Durian-Qwen4-35B-A3B-Uncensored-GGUF", "Durian-Qwen4-35B-A3B-00001-of-00002.gguf", "mtphead-Qwen4-35B-A3B_Q4_K.gguf", 27393094144, 1410, 12316, 432, 970, 10987, "uncensored", "0.201", "0.269", false)
AIDEV_MODEL(ternberry, "Ternberry", "aidevgen/Ternberry-Qwen4-35B-A3B-Ternary-GGUF", "Ternberry-Qwen4-35B-A3B-00001-of-00002.gguf", "", 17289433984, 1398, 8640, 432, 516, 5494, "ternary", "0.586", "0.651", true)
