#pragma once

// aidevgen launcher: RAM-speed hint from SMBIOS type 17 (Memory Device), virtual-machine detection from
// SMBIOS type 1 (System Information), and the hardware-change fingerprint used to show the hint only once
// per hardware change. Pure logic only, no OS calls - unit-tested the same way as launcher-core.cpp (the
// raw SMBIOS bytes are read by launcher-main.cpp via GetSystemFirmwareTable('RSMB', ...) on Windows, or
// /sys/firmware/dmi/tables/DMI on Linux, and handed in here).
//
// why hedged, never a bald "XMP is off": no CPUID/SMBIOS field reports the CPU's or motherboard's own
// supported memory speed ceiling, so a stick running below its rated speed is sometimes a platform limit,
// not a disabled XMP/EXPO profile.

#include "launcher-core.h"

#include <cstdint>
#include <string>
#include <vector>

struct memory_info {
    int  dimms_populated = 0; // SMBIOS type 17 entries with a non-zero Size
    int  slots           = 0; // every type 17 entry, populated or not
    int  rated_mts       = 0; // Speed, MT/s
    int  running_mts     = 0; // Configured Memory Speed, MT/s
    bool known           = false;
};

// walks the raw SMBIOS structure table (type 17 entries: Size, Speed, Configured Memory Speed); an empty
// slot (Size == 0) is counted in `slots` only. a speed outside 800-12000 MT/s (0 included: SMBIOS's own
// "unknown" value), an empty/truncated table, or being inside a detected VM (smbios_is_virtual_machine,
// called internally) all leave `known` false
memory_info parse_smbios_memory(const std::vector<uint8_t> & raw_smbios);

// SMBIOS type 1 (System Information) Manufacturer/Product Name: "VMware", "innotek GmbH"/"VirtualBox",
// "QEMU", "Xen", "Parallels" in the manufacturer, or product "Virtual Machine" (Hyper-V's synthetic BIOS,
// manufacturer "Microsoft Corporation"). "Microsoft Corporation" alone is not enough - that's also what a
// real Surface laptop reports
bool smbios_is_virtual_machine(const std::vector<uint8_t> & raw_smbios);

// "" when fine, unknown, or inside a VM; otherwise one or both of the slow-speed and single-stick
// sentences below, space-joined
std::string memory_advice(const memory_info & m);

// "rated S MT/s, running R MT/s, K of N slots used", or "unknown" (used by the --benchmark report)
std::string memory_summary(const memory_info & m);

// a short, deterministic text summarizing `hw` and `m`, so a later start can tell whether anything
// hardware-relevant changed. v1.2.7: hw.other_gpus are not in it, on purpose: every PC with built-in graphics would
// have another key after the update and lose the speeds it measured (launcher-measured.h)
std::string hardware_fingerprint(const hw_info & hw, const memory_info & m);

// true when `cached` (the previous start's fingerprint) differs from `now` - a missing or corrupt cache
// (any text that isn't exactly `now`) counts as changed
bool fingerprint_changed(const std::string & cached, const std::string & now);
