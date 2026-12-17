#include "launcher-memory.h"

// pure logic only: no OS calls in this file, so the unit test builds with nothing but this file (plus
// launcher-core.cpp for hw_info's helpers it doesn't actually need, but shares the header with)

static const int MIN_PLAUSIBLE_MTS = 800;   // DDR3 starts around here; below this a value is stale/bogus
static const int MAX_PLAUSIBLE_MTS = 12000; // well above any shipping DDR5 kit; guards IBM-style stale DMI

static bool contains(const std::string & s, const char * sub) {
    return s.find(sub) != std::string::npos;
}

// one raw SMBIOS structure: its type, its formatted-section bytes (length `len`, header included), and
// its string-set, 1-indexed (string index 0 always means "no string")
template <typename F>
static void walk_smbios_structures(const std::vector<uint8_t> & raw, F && fn) {
    size_t       i = 0;
    const size_t n = raw.size();
    while (i + 4 <= n) {
        const uint8_t type   = raw[i];
        const uint8_t length = raw[i + 1];
        if (length < 4 || i + length > n) {
            break; // malformed or truncated: stop rather than read past the buffer
        }
        if (type == 127) {
            break; // end-of-table marker
        }

        const uint8_t * data = raw.data() + i;

        // the string-set: zero or more NUL-terminated strings, ending with one extra NUL byte. no
        // strings at all is the same shape with zero strings before that extra byte
        size_t                   pos = i + length;
        std::vector<std::string> strings;
        while (pos < n) {
            if (pos == i + (size_t) length && raw[pos] == 0) {
                ++pos; // the "no strings" case: this 0 and the next one are the double-NUL terminator
                if (pos < n && raw[pos] == 0) {
                    ++pos;
                }
                break;
            }
            const size_t start = pos;
            while (pos < n && raw[pos] != 0) {
                ++pos;
            }
            strings.emplace_back(reinterpret_cast<const char *>(&raw[start]), pos - start);
            if (pos < n) {
                ++pos; // this string's own terminator
            }
            if (pos < n && raw[pos] == 0) {
                ++pos; // the extra terminator: end of the string-set
                break;
            }
        }

        fn(type, data, (size_t) length, strings);

        if (pos <= i) {
            break; // no progress: refuse to loop forever on malformed input
        }
        i = pos;
    }
}

static int read_u16(const uint8_t * data, size_t off) {
    return (int) data[off] | ((int) data[off + 1] << 8);
}

static bool plausible_mts(int v) {
    return v >= MIN_PLAUSIBLE_MTS && v <= MAX_PLAUSIBLE_MTS;
}

bool smbios_is_virtual_machine(const std::vector<uint8_t> & raw_smbios) {
    bool is_vm = false;
    walk_smbios_structures(raw_smbios, [&](uint8_t type, const uint8_t * data, size_t len,
                                            const std::vector<std::string> & strings) {
        if (type != 1) {
            return;
        }
        auto str_at = [&](size_t off) -> std::string {
            if (len <= off) {
                return "";
            }
            const uint8_t idx = data[off];
            if (idx == 0 || (size_t) idx > strings.size()) {
                return "";
            }
            return strings[idx - 1];
        };
        const std::string manufacturer = str_at(0x04); // System Information: Manufacturer
        const std::string product      = str_at(0x05); // System Information: Product Name

        if (contains(manufacturer, "VMware") || contains(manufacturer, "innotek GmbH") ||
            contains(manufacturer, "VirtualBox") || contains(manufacturer, "QEMU") ||
            contains(manufacturer, "Xen") || contains(manufacturer, "Parallels")) {
            is_vm = true;
        }
        // Hyper-V reports manufacturer "Microsoft Corporation" - also what a real Surface laptop
        // reports, so manufacturer alone never decides this; its product string is the tell
        if (product == "Virtual Machine") {
            is_vm = true;
        }
    });
    return is_vm;
}

memory_info parse_smbios_memory(const std::vector<uint8_t> & raw_smbios) {
    memory_info m;
    int         rated   = 0;
    int         running = 0;
    bool        have_speed = false;

    walk_smbios_structures(raw_smbios, [&](uint8_t type, const uint8_t * data, size_t len,
                                            const std::vector<std::string> &) {
        if (type != 17) {
            return;
        }
        if (len < 0x0E) {
            return; // too short to even hold Size: can't tell if this slot is populated
        }
        const int size = read_u16(data, 0x0C);
        ++m.slots;
        if (size == 0) {
            return; // no module installed in this slot
        }
        ++m.dimms_populated;

        if (len < 0x22) {
            return; // too short to hold Speed (0x15) and Configured Memory Speed (0x20)
        }
        const int speed      = read_u16(data, 0x15);
        const int configured = read_u16(data, 0x20);
        if (plausible_mts(speed) && plausible_mts(configured)) {
            rated      = speed;
            running    = configured;
            have_speed = true;
        }
    });

    m.rated_mts   = have_speed ? rated   : 0;
    m.running_mts = have_speed ? running : 0;
    m.known       = have_speed;

    if (smbios_is_virtual_machine(raw_smbios)) {
        m.known = false; // a hypervisor's synthetic SMBIOS numbers say nothing about the host's RAM
    }
    return m;
}

std::string memory_advice(const memory_info & m) {
    if (!m.known) {
        return "";
    }
    std::string out;
    if (m.running_mts < m.rated_mts) {
        out += "Your memory runs at " + std::to_string(m.running_mts) + " MT/s but is rated for " +
               std::to_string(m.rated_mts) +
               " MT/s. If your CPU and motherboard support the higher speed, turning on XMP (Intel) or "
               "EXPO (AMD) in the BIOS settings may make the AI faster. Some CPUs and motherboards only "
               "support a lower speed than the memory is rated for, so check their specifications first.";
    }
    if (m.slots >= 2 && m.dimms_populated == 1) {
        if (!out.empty()) {
            out += " ";
        }
        out += "Only one memory stick is fitted. Adding a matching second stick usually makes the AI faster.";
    }
    return out;
}

std::string memory_summary(const memory_info & m) {
    if (!m.known) {
        return "unknown";
    }
    return "rated " + std::to_string(m.rated_mts) + " MT/s, running " + std::to_string(m.running_mts) +
           " MT/s, " + std::to_string(m.dimms_populated) + " of " + std::to_string(m.slots) + " slots used";
}

std::string hardware_fingerprint(const hw_info & hw, const memory_info & m) {
    std::string s = "ram=" + std::to_string(hw.ram_bytes) + ";logical=" + std::to_string(hw.logical_cores) +
                    ";physical=" + std::to_string(hw.physical_cores) + ";mem=" + (m.known ? "1" : "0") +
                    "," + std::to_string(m.dimms_populated) + "," + std::to_string(m.slots) + "," +
                    std::to_string(m.rated_mts) + "," + std::to_string(m.running_mts);
    for (const auto & g : hw.gpus) {
        s += ";gpu=" + g.backend + "," + g.dev_name + "," + std::to_string(g.vram_total);
    }
    return s;
}

bool fingerprint_changed(const std::string & cached, const std::string & now) {
    return cached != now; // empty (missing file) or garbled (corrupt file) is never equal to `now` either
}
