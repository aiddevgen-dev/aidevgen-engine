#include "server-chat-store.h"

#include "server-stream.h"
#include "server-task.h"
#include "server-unread.h"

#include "file-lock.h"
#include "hash/hash.h"
#include "log.h"
#include "speculative.h"
#include "../../src/llama-ext.h" // llama_state_seq_compat_id

#if defined(_WIN32)
#    define WIN32_LEAN_AND_MEAN
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>
#endif

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <regex>
#include <set>

namespace fs = std::filesystem;

// v1.2.6: what happens when the two switches are not set
static constexpr bool STORE_APPEND_DEFAULT = false; // AIDEV_CHAT_STORE_APPEND
static constexpr bool STORE_ASYNC_DEFAULT  = false; // AIDEV_CHAT_STORE_ASYNC

// conversation ids that are kept for requests that wait or run. a request that never ran leaves its id behind, so there
// has to be an end: far more than an app ever has waiting
static constexpr size_t MAX_CONV_IDS = 1024;

static const char * EXT_CHAT  = ".chat";
static const char * EXT_DRAFT = ".draft";
static const char * EXT_ROWS  = ".rows";
static const char * EXT_TMP   = ".tmp";

// sub-folders with another name are not ours and are left alone
static const std::regex re_setup("k[0-9]+(v[0-9]+)?-i[01]-g[0-9]+-p[0-9]+-[0-9a-f]{16}");

//
// the rules
//

std::string server_chat_store_setup(int bits_k, int bits_v, bool small_index, int n_guesses, int n_places, const std::string & id) {
    std::string res = "k" + std::to_string(bits_k);
    if (bits_v != bits_k) {
        res += "v" + std::to_string(bits_v);
    }
    return res + "-i" + (small_index ? "1" : "0") + "-g" + std::to_string(n_guesses) + "-p" + std::to_string(n_places) + "-" + id;
}

bool server_chat_store_fits(uint64_t used, uint64_t size_old, uint64_t size, uint64_t limit, uint64_t drive_free) {
    // the old file is only deleted when the new one is there, so the drive needs room for both
    if (drive_free < SERVER_CHAT_STORE_DRIVE_FREE || drive_free - SERVER_CHAT_STORE_DRIVE_FREE < size) {
        return false;
    }
    if (limit == 0) {
        return true;
    }
    const uint64_t used_after = used - std::min(used, size_old);
    return size <= limit && used_after <= limit - size;
}

// a chat that was stopped while it was read ends before its last message does
static int32_t get_head(const server_chat_meta & stored) {
    return stored.n_head > 0 ? std::min(stored.n_head, stored.n_tokens) : stored.n_tokens;
}

bool server_chat_is_same(const server_chat_meta & stored, int32_t n_common, int32_t n_tokens, const std::string & conv_id) {
    if (stored.n_tokens <= 0 || n_common <= 0) {
        return false;
    }
    if (stored.conv_id != conv_id && !stored.conv_id.empty()) {
        return false;
    }
    // everything up to the last message is there. the reply can differ: the app leaves its thinking out, or asks again
    if (n_common >= get_head(stored)) {
        return true;
    }
    // an earlier message was changed. half of it has to be the same: an app can send another text with the id of the chat,
    // and that must not take the place of the chat
    return !conv_id.empty() && stored.conv_id == conv_id && 2*(int64_t) n_common >= n_tokens;
}

bool server_chat_is_side_job(const server_chat_meta & stored, int32_t n_common, const std::string & conv_id) {
    return stored.n_tokens > 0 && !stored.conv_id.empty() && conv_id.empty() && n_common >= get_head(stored);
}

int32_t server_chat_usable(const server_chat_meta & stored, int32_t n_common, int32_t n_tokens, bool can_cut) {
    // at least one token has to be read to get a reply
    if (n_common == stored.n_tokens && n_common < n_tokens) {
        return n_common;
    }
    if (can_cut) {
        return std::max(0, std::min(n_common, n_tokens - 1));
    }
    int32_t res = 0;
    for (const int32_t n : stored.n_states) {
        if (n <= n_common && n < n_tokens) {
            res = std::max(res, n);
        }
    }
    return res;
}

std::list<server_chat_state> server_chat_pick_states(const std::list<server_chat_state> & all) {
    if (all.empty()) {
        return {};
    }
    if (all.front()->n_tokens == all.back()->n_tokens) {
        return { all.back() };
    }
    return { all.front(), all.back() };
}

bool server_chat_copy_fits(uint64_t size, uint64_t ram_free) {
    return size <= SERVER_CHAT_STORE_COPY_MAX && size <= ram_free/SERVER_CHAT_STORE_COPY_SHARE;
}

std::vector<server_chat_part> server_chat_cut_parts(const std::vector<server_chat_part> & parts, const server_chat_mark & mark) {
    std::vector<server_chat_part> res;
    int64_t n_rows = 0;
    for (const auto & part : parts) {
        if (part.n0[0] >= mark.n_tokens) {
            break;
        }
        res.push_back(part);
        res.back().n_use[0] = std::min(part.n_use[0], mark.n_tokens);
        res.back().n_use[1] = std::min(part.n_use[1], mark.n_draft);
        n_rows += part.n1[0] - part.n0[0];
    }
    // the next store adds one file
    if (res.size() >= SERVER_CHAT_STORE_MAX_PARTS || n_rows > 2*(int64_t) mark.n_tokens) {
        return {};
    }
    return res;
}

// four sums side by side, each one mixes in 8 bytes (the steps and numbers of xxHash64)
static constexpr uint64_t SUM_P1 = 0x9E3779B185EBCA87ull;
static constexpr uint64_t SUM_P2 = 0xC2B2AE3D27D4EB4Full;
static constexpr uint64_t SUM_P3 = 0x165667B19E3779F9ull;

static uint64_t sum_rotate(uint64_t x, int n) {
    return (x << n) | (x >> (64 - n));
}

static void sum_block(uint64_t s[4], const uint8_t * p) {
    for (int i = 0; i < 4; i++) {
        uint64_t x;
        memcpy(&x, p + 8*i, 8);
        s[i] = sum_rotate(s[i] + x*SUM_P2, 31)*SUM_P1;
    }
}

void server_chat_sum::add(const void * data, size_t size) {
    const uint8_t * p = (const uint8_t *) data;

    const size_t n_buf = n % 32;
    n += size;

    if (n_buf > 0) {
        const size_t n_add = std::min(size, 32 - n_buf);
        memcpy(buf + n_buf, p, n_add);
        p    += n_add;
        size -= n_add;
        if (n_buf + n_add < 32) {
            return;
        }
        sum_block(s, buf);
    }
    for (; size >= 32; size -= 32, p += 32) {
        sum_block(s, p);
    }
    if (size > 0) {
        memcpy(buf, p, size);
    }
}

uint64_t server_chat_sum::get() const {
    uint64_t t[4] = { s[0], s[1], s[2], s[3] };
    if (n % 32 > 0) {
        uint8_t last[32] = { 0 };
        memcpy(last, buf, n % 32);
        sum_block(t, last);
    }
    uint64_t res = n;
    for (const uint64_t x : t) {
        res = sum_rotate(res ^ x, 27)*SUM_P1 + SUM_P3;
    }
    res = (res ^ (res >> 33))*SUM_P2;
    res = (res ^ (res >> 29))*SUM_P3;
    return res ^ (res >> 32);
}

//
// the file of a chat. the chat memory comes first, as llama_state_seq_save_file wrote it, the rest is added after it
//

struct server_chat_file_tail {
    // in bytes, in the order of the file
    uint64_t size_memory = 0;
    uint64_t size_states = 0;
    uint64_t size_spec   = 0;
    uint64_t size_tokens = 0; // server_tokens::serialize()
    uint64_t size_info   = 0;

    uint64_t size_draft  = 0; // of the .draft file

    // to be increased when the file format changes
    // 4: a chat in one file. two check sums stand before the tail: of everything before them in the .chat file, and of the
    //    .draft file. 2 was the same without them, such a file is not loaded: nothing says that it is what was written
    uint32_t version = 4;
    uint32_t magic   = 0x54414843; // "CHAT"
};
static_assert(sizeof(server_chat_file_tail) == 56, "unexpected tail size");

// the version of a .chat file whose rows are in .rows files. the check sum of everything before it stands before the tail
static constexpr uint32_t VERSION_PARTS = 3;

// bytes of the check sums before the tail
static constexpr uint64_t SIZE_SUMS_WHOLE = 2*sizeof(uint64_t);
static constexpr uint64_t SIZE_SUMS_PARTS = sizeof(uint64_t);

// at the end of a .rows file
struct server_chat_rows_tail {
    uint64_t name = 0; // the name of the file as a number, it is not used under another one
    uint64_t size = 0; // of the rows, in bytes
    uint64_t sum  = 0;

    uint32_t version = 1; // to be increased when the file format changes
    uint32_t magic   = 0x53574f52; // "ROWS"
};
static_assert(sizeof(server_chat_rows_tail) == 32, "unexpected tail size");

template <typename T>
static void read_bytes(std::ifstream & in, T * data, uint64_t size) {
    in.read((char *) data, size);
    if (!in.good()) {
        throw std::runtime_error("cannot read the file");
    }
}

template <typename T>
static void read_bytes(std::ifstream & in, T & data, uint64_t size) {
    data.resize(size / sizeof(data[0]));
    read_bytes(in, data.data(), size);
}

static void write_bytes(std::ofstream & out, const void * data, size_t size) {
    out.write((const char *) data, size);
}

static json parts_to_json(const std::vector<server_chat_part> & parts) {
    json res = json::array();
    for (const auto & part : parts) {
        res.push_back({
            {"name",  part.name},
            {"size",  part.size},
            {"sum",   part.sum},
            {"n0",    json::array({part.n0[0],    part.n0[1]})},
            {"n1",    json::array({part.n1[0],    part.n1[1]})},
            {"n_use", json::array({part.n_use[0], part.n_use[1]})},
        });
    }
    return res;
}

static json marks_to_json(const std::vector<server_chat_mark> & marks) {
    json res = json::array();
    for (const auto & mark : marks) {
        res.push_back({
            {"n_tokens", mark.n_tokens},
            {"n_draft",  mark.n_draft},
            {"sum",      mark.sum},
        });
    }
    return res;
}

static bool is_hex(const std::string & name);

// throws unless the parts have every token of the chat, one after the other
static void parts_from_json(const json & info, server_chat & chat) {
    int32_t n[2] = { 0, 0 };
    for (const json & cur : info.at("parts")) {
        server_chat_part part;
        part.name = cur.at("name").get<std::string>();
        part.size = cur.at("size").get<uint64_t>();
        part.sum  = cur.at("sum").get<uint64_t>();

        bool is_ok = is_hex(part.name); // it becomes a part of a path
        for (int i = 0; i < 2; i++) {
            part.n0   [i] = cur.at("n0").at(i).get<int32_t>();
            part.n1   [i] = cur.at("n1").at(i).get<int32_t>();
            part.n_use[i] = cur.at("n_use").at(i).get<int32_t>();

            is_ok = is_ok && part.n0[i] == n[i] && part.n0[i] <= part.n_use[i] && part.n_use[i] <= part.n1[i];
            n[i]  = part.n_use[i];
        }
        if (!is_ok) {
            throw std::runtime_error("the info in the file is wrong");
        }
        chat.parts.push_back(std::move(part));
    }
    if (n[0] != chat.meta.n_tokens) {
        throw std::runtime_error("the info in the file is wrong");
    }
    for (const json & cur : info.at("marks")) {
        chat.marks.push_back({ cur.at("n_tokens").get<int32_t>(), cur.at("n_draft").get<int32_t>(), cur.at("sum").get<uint64_t>() });
    }
}

static json info_to_json(const server_chat_meta & meta, const std::list<server_chat_state> & states) {
    json res_states = json::array();
    for (const auto & state : states) {
        res_states.push_back({
            {"n_tokens",  state->n_tokens},
            {"pos_min",   state->pos_min},
            {"pos_max",   state->pos_max},
            {"size_tgt",  state->data_tgt.size()},
            {"size_dft",  state->data_dft.size()},
            {"size_spec", state->data_spec.size()},
        });
    }
    return {
        {"conv_id",       meta.conv_id},
        {"n_tokens",      meta.n_tokens},
        {"n_head",        meta.n_head},
        {"n_system",      meta.n_system},
        {"last_user_pos", meta.last_user_pos},
        {"stored",        meta.t_stored},
        {"states",        res_states},
    };
}

// reads what comes after the chat memory, throws if it is not a complete file of a chat
// with_tokens: the other setups have another model, their tokens are not needed
// returns the bytes of the chat memory at its start
static uint64_t read_file(const fs::path & path, uint64_t size_file, uint64_t size_draft, bool with_tokens, bool with_state, bool has_mtmd, server_chat & chat) {
    server_chat_file_tail tail;
    if (size_file < sizeof(tail)) {
        throw std::runtime_error("the file is not complete");
    }

    std::ifstream in(path, std::ios::binary);
    in.seekg(size_file - sizeof(tail));
    read_bytes(in, &tail, sizeof(tail));
    const bool in_parts = tail.version == VERSION_PARTS;
    if (tail.magic != server_chat_file_tail().magic || (tail.version != server_chat_file_tail().version && !in_parts)) {
        throw std::runtime_error("the file is not complete or from another version");
    }

    const uint64_t size_sum = in_parts ? SIZE_SUMS_PARTS : SIZE_SUMS_WHOLE;
    if (size_file < sizeof(tail) + size_sum) {
        throw std::runtime_error("the file is not complete");
    }

    uint64_t remaining = size_file - sizeof(tail) - size_sum;
    for (const uint64_t size : { tail.size_memory, tail.size_states, tail.size_spec, tail.size_tokens, tail.size_info }) {
        if (size > remaining) {
            throw std::runtime_error("the sizes in the file are wrong");
        }
        remaining -= size;
    }
    if (remaining != 0 || tail.size_draft != size_draft || tail.size_tokens % sizeof(llama_token) != 0) {
        throw std::runtime_error("the sizes in the file are wrong");
    }

    const uint64_t pos_info   = size_file - sizeof(tail) - size_sum - tail.size_info;
    const uint64_t pos_tokens = pos_info - tail.size_tokens;

    std::string text;
    in.seekg(pos_info);
    read_bytes(in, text, tail.size_info);

    const json info = json::parse(text);
    chat.meta.conv_id       = info.at("conv_id").get<std::string>();
    chat.meta.n_tokens      = info.at("n_tokens").get<int32_t>();
    chat.meta.n_head        = info.at("n_head").get<int32_t>();
    chat.meta.n_system      = info.at("n_system").get<int32_t>();
    chat.meta.last_user_pos = info.at("last_user_pos").get<int32_t>();
    chat.meta.t_stored      = info.at("stored").get<int64_t>();

    if (chat.meta.n_tokens <= 0) {
        throw std::runtime_error("the info in the file is wrong");
    }

    if (in_parts) {
        parts_from_json(info, chat);
    }

    uint64_t remaining_states = tail.size_states;
    in.seekg(tail.size_memory);
    const json & states = info.at("states");
    for (size_t i = 0; i < states.size(); i++) {
        const json & cur = states.at(i);

        const int32_t n_tokens = cur.at("n_tokens").get<int32_t>();
        if (n_tokens <= 0 || n_tokens > chat.meta.n_tokens) {
            throw std::runtime_error("the info in the file is wrong");
        }
        chat.meta.n_states.push_back(n_tokens);

        const uint64_t size_tgt  = cur.at("size_tgt").get<uint64_t>();
        const uint64_t size_dft  = cur.at("size_dft").get<uint64_t>();
        const uint64_t size_spec = cur.at("size_spec").get<uint64_t>();
        for (const uint64_t size : { size_tgt, size_dft, size_spec }) {
            if (size > remaining_states) {
                throw std::runtime_error("the sizes in the file are wrong");
            }
            remaining_states -= size;
        }

        if (with_state) {
            auto state = std::make_shared<common_prompt_checkpoint>();
            state->n_tokens = n_tokens;
            state->pos_min  = cur.at("pos_min").get<int32_t>();
            state->pos_max  = cur.at("pos_max").get<int32_t>();
            read_bytes(in, state->data_tgt,  size_tgt);
            read_bytes(in, state->data_dft,  size_dft);
            read_bytes(in, state->data_spec, size_spec);
            chat.states.push_back(std::move(state));
        }
    }
    if (remaining_states != 0) {
        throw std::runtime_error("the sizes in the file are wrong");
    }

    if (with_state) {
        read_bytes(in, chat.spec, tail.size_spec);
    }

    if (with_tokens) {
        llama_tokens packed;
        in.seekg(pos_tokens);
        read_bytes(in, packed, tail.size_tokens);
        chat.tokens = server_tokens::deserialize(packed, has_mtmd);
        if (chat.tokens.size() != (size_t) chat.meta.n_tokens) {
            throw std::runtime_error("the tokens in the file are wrong");
        }
    }

    return tail.size_memory;
}

//
// files
//

static bool is_hex(const std::string & name) {
    return name.size() == 16 && name.find_first_not_of("0123456789abcdef") == std::string::npos;
}

// "0123456789abcdef.chat" -> "0123456789abcdef", empty if it is not one of our files
static std::string strip_ext(const std::string & file, const std::string & ext) {
    if (file.size() != 16 + ext.size() || file.compare(16, std::string::npos, ext) != 0 || !is_hex(file.substr(0, 16))) {
        return "";
    }
    return file.substr(0, 16);
}

static std::string make_name(const server_tokens & tokens) {
    static const char hex[] = "0123456789abcdef";

    const auto hash = tokens.get_hash();

    std::string res;
    for (size_t i = 0; i < 8; i++) {
        res += hex[hash[i] >> 4];
        res += hex[hash[i] & 0xf];
    }
    return res;
}

static uint64_t get_size(const fs::path & path) {
    std::error_code ec;
    const auto res = fs::file_size(path, ec);
    return ec ? 0 : res;
}

static int64_t to_seconds(fs::file_time_type t) {
    const auto age = std::chrono::duration_cast<std::chrono::seconds>(fs::file_time_type::clock::now() - t);
    return std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count() - age.count();
}

// empty if the name cannot be written in the code page of this PC. then it is not one of ours
static std::string get_name(const fs::path & path) {
    try {
        return path.filename().string();
    } catch (const std::exception &) {
        return "";
    }
}

// calls f for every entry of a folder. false: the drive did not give all of them
// not a range-for: its step throws when the drive fails in the middle, and here nothing may end the engine
template <typename F>
static bool for_each_entry(const fs::path & dir, F f) {
    std::error_code ec;
    fs::directory_iterator it(dir, ec);
    while (!ec && it != fs::directory_iterator()) {
        f(*it);
        it.increment(ec);
    }
    return !ec;
}

// calls f(name of the sub-folder, path, name of the file) for every file in the sub-folders of the store
// false: the drive did not give all of them
template <typename F>
static bool for_each_file(const fs::path & dir, F f) {
    bool has_all_files = true;
    const bool has_all_folders = for_each_entry(dir, [&](const fs::directory_entry & sub) {
        std::error_code ec;
        const std::string setup = get_name(sub.path());
        if (!sub.is_directory(ec) || !std::regex_match(setup, re_setup)) {
            return;
        }
        const bool is_complete = for_each_entry(sub.path(), [&](const fs::directory_entry & file) {
            std::error_code ec;
            if (file.is_regular_file(ec)) {
                f(setup, file, get_name(file.path()));
            }
        });
        has_all_files = has_all_files && is_complete;
    });
    return has_all_folders && has_all_files;
}

// adds the first `size` bytes of a file to a check sum, throws if they cannot be read
static void sum_file(const fs::path & path, uint64_t size, server_chat_sum & sum) {
    if (size == 0) {
        return;
    }
    std::ifstream in(path, std::ios::binary);
    std::vector<char> buf(1024*1024);
    for (uint64_t left = size; left > 0; ) {
        const uint64_t n = std::min<uint64_t>(left, buf.size());
        read_bytes(in, buf.data(), n);
        sum.add(buf.data(), n);
        left -= n;
    }
}

// a chat in one file: throws if a byte of its .chat file or of its .draft file is not what was written. both files are read
// to their end before anything touches the chat memory
static void check_whole(const fs::path & path_chat, const fs::path & path_draft) {
    const uint64_t size_chat = get_size(path_chat);
    if (size_chat < sizeof(server_chat_file_tail) + SIZE_SUMS_WHOLE) {
        throw std::runtime_error("the file is not complete");
    }
    const uint64_t size_summed = size_chat - sizeof(server_chat_file_tail) - SIZE_SUMS_WHOLE;

    server_chat_sum sum_chat;
    sum_file(path_chat, size_summed, sum_chat);

    uint64_t expected[2] = { 0, 0 };
    {
        std::ifstream in(path_chat, std::ios::binary);
        in.seekg(size_summed);
        read_bytes(in, &expected[0], sizeof(expected));
    }
    if (expected[0] != sum_chat.get()) {
        throw std::runtime_error("the file is not what was written");
    }

    server_chat_sum sum_draft;
    sum_file(path_draft, get_size(path_draft), sum_draft);
    if (expected[1] != sum_draft.get()) {
        throw std::runtime_error("the file with the guesses is not what was written");
    }
}

// reads the chat memory of a chat in parts, throws if a byte of it is not what was written
static void read_parts(const fs::path & path, uint64_t size_memory, const server_chat & chat, const server_chat_parts_read & read) {
    // the .chat file first, all of it, before anything touches the chat memory
    {
        std::ifstream in(path, std::ios::binary);
        std::vector<char> buf(1024*1024);
        server_chat_sum sum;
        for (uint64_t left = get_size(path) - sizeof(server_chat_file_tail) - SIZE_SUMS_PARTS; left > 0; ) {
            const uint64_t n = std::min<uint64_t>(left, buf.size());
            read_bytes(in, buf.data(), n);
            sum.add(buf.data(), n);
            left -= n;
        }
        uint64_t expected = 0;
        read_bytes(in, &expected, sizeof(expected));
        if (expected != sum.get()) {
            throw std::runtime_error("the file is not what was written");
        }
    }

    const auto path_rows = [&](const server_chat_part & part) {
        return path.parent_path() / (part.name + EXT_ROWS);
    };

    for (const auto & part : chat.parts) {
        server_chat_rows_tail tail;
        if (part.size < sizeof(tail) || get_size(path_rows(part)) != part.size) {
            throw std::runtime_error("a file with a part of the chat is not there or not complete");
        }
        std::ifstream in(path_rows(part), std::ios::binary);
        in.seekg(part.size - sizeof(tail));
        read_bytes(in, &tail, sizeof(tail));

        const server_chat_rows_tail expected;
        if (tail.magic != expected.magic || tail.version != expected.version || tail.name != std::stoull(part.name, nullptr, 16) ||
                tail.size != part.size - sizeof(tail) || tail.sum != part.sum) {
            throw std::runtime_error("a file with a part of the chat is not the one that was written");
        }
    }

    // gives out the first `left` bytes of a file, every one of them once
    const auto read_all = [](const fs::path & path, uint64_t left, server_chat_sum & sum, const std::function<bool(const server_chat_read_t &)> & read) {
        std::ifstream in(path, std::ios::binary);
        std::vector<char> buf;
        const bool ok = read([&](void * data, size_t size) {
            if (size > left) {
                return false;
            }
            left -= size;
            if (data != nullptr) {
                in.read((char *) data, size);
                sum.add(data, size);
                return in.good();
            }
            for (buf.resize(1024*1024); size > 0 && in.good(); ) {
                const size_t n = std::min(size, buf.size());
                in.read(buf.data(), n);
                sum.add(buf.data(), n);
                size -= n;
            }
            return in.good();
        });
        if (!ok || left != 0) {
            throw std::runtime_error("the chat memory does not fit");
        }
    };

    server_chat_sum sum_rest;
    read_all(path, size_memory, sum_rest, [&](const server_chat_read_t & get) { return read.rest(chat.parts, get); });

    for (const auto & part : chat.parts) {
        server_chat_sum sum;
        read_all(path_rows(part), part.size - sizeof(server_chat_rows_tail), sum, [&](const server_chat_read_t & get) { return read.rows(part, get); });
        if (sum.get() != part.sum) {
            throw std::runtime_error("a file with a part of the chat is not what was written");
        }
    }
}

// writes a .rows file, throws if it is not there as a whole. returns what the .chat file has to know of it
static server_chat_part write_rows(const fs::path & path, const std::string & name, const server_chat_parts_write & parts) {
    server_chat_rows_tail tail;
    server_chat_sum sum;

    std::ofstream out(path, std::ios::binary);
    const bool ok = parts.rows([&](const void * data, size_t size) {
        write_bytes(out, data, size);
        sum.add(data, size);
        tail.size += size;
        return out.good();
    });
    tail.name = std::stoull(name, nullptr, 16);
    tail.sum  = sum.get();
    write_bytes(out, &tail, sizeof(tail));
    out.close();

    server_chat_part res = parts.part;
    res.name = name;
    res.size = tail.size + sizeof(tail);
    res.sum  = tail.sum;
    if (!ok || !out.good() || get_size(path) != res.size) {
        throw std::runtime_error("the chat memory could not be written");
    }
    return res;
}

// only under the file lock: another engine could be in the middle of a write
static void remove_rests(const fs::path & dir) {
    std::error_code ec;
    for_each_file(dir, [&](const std::string &, const fs::directory_entry & file, const std::string & name) {
        const bool is_tmp = !strip_ext(name, std::string(EXT_CHAT) + EXT_TMP).empty() || !strip_ext(name, std::string(EXT_DRAFT) + EXT_TMP).empty() ||
            !strip_ext(name, std::string(EXT_ROWS) + EXT_TMP).empty();

        // the chat file is the last one that is written and the first one that is deleted
        const bool is_orphan = !strip_ext(name, EXT_DRAFT).empty() && !fs::exists(fs::path(file.path()).replace_extension(EXT_CHAT), ec);

        if (is_tmp || is_orphan) {
            fs::remove(file.path(), ec);
        }
    });
}

//
// server_chat_store
//

fs::path server_chat_store::path_of(const server_chat_entry & e, const char * ext) const {
    return dir / e.setup / (e.name + ext);
}

static uint64_t get_ram_free();

bool server_chat_store::open(const server_chat_store_config & config_new) {
    on = false;

    std::lock_guard<std::mutex> lock_files(mutex_files);
    std::lock_guard<std::mutex> lock_list(mutex);

    config = config_new;
    entries.clear();
    rows_files.clear();
    parts_kept.clear();
    {
        std::lock_guard<std::mutex> lock_places(mutex_places);
        places.assign(std::max(0, config.n_places), {});
        conv_ids.clear();
    }
    keys_replaced.clear();
    n_not_stored = 0;
    size_wanted  = 0;
    last_failed  = false;
    n_failed     = 0;

    if (config.dir.empty()) {
        return false;
    }

    std::error_code ec;
    dir = fs::absolute(config.dir, ec);
    fs::create_directories(dir, ec);
    if (!fs::is_directory(dir, ec)) {
        SRV_WRN("the folder for stored chats cannot be used, chats are not stored: '%s'\n", config.dir.c_str());
        return false;
    }

    drive_free = [this]() {
        std::error_code ec;
        return (uint64_t) fs::space(dir, ec).available;
    };
    ram_free = get_ram_free;

    common_file_lock lock((dir / ".lock").string());
    const bool is_alone = lock.acquire();
    if (is_alone) {
        remove_rests(dir);
    }
    const bool is_complete = refresh();
    // rows can belong to a chat file that the drive did not list
    if (is_alone && is_complete) {
        remove_lost_rows();
    }

    SRV_INF("chats are stored in '%s': %zu chats, %.1f MiB (limit: %.1f MiB, 0 = none), setup '%s'\n",
            dir.string().c_str(), entries.size(), used() / (1024.0 * 1024.0), config.limit / (1024.0 * 1024.0), config.setup.c_str());

    on = true;
    return true;
}

bool server_chat_store::refresh() {
    entry_list res;
    std::map<std::string, uint64_t> res_rows;

    const bool is_complete = for_each_file(dir, [&](const std::string & setup, const fs::directory_entry & file, const std::string & name) {
        if (!strip_ext(name, EXT_ROWS).empty()) {
            res_rows[rows_key(setup, strip_ext(name, EXT_ROWS))] = get_size(file.path());
            return;
        }

        server_chat_entry entry;
        entry.setup = setup;
        entry.name  = strip_ext(name, EXT_CHAT);
        if (entry.name.empty()) {
            return;
        }

        const uint64_t size_file  = get_size(file.path());
        const uint64_t size_draft = get_size(path_of(entry, EXT_DRAFT));

        std::error_code ec;
        entry.size   = size_file + size_draft;
        entry.t_used = file.last_write_time(ec);

        const auto it = std::find_if(entries.begin(), entries.end(), [&](const auto & cur) {
            return cur.setup == entry.setup && cur.name == entry.name && cur.size == entry.size;
        });
        if (it != entries.end()) {
            // a known file is not read again
            it->t_used = entry.t_used;
            res.splice(res.end(), entries, it);
            return;
        }

        try {
            server_chat chat;
            read_file(file.path(), size_file, size_draft, setup == config.setup, false, config.has_mtmd, chat);
            entry.meta     = std::move(chat.meta);
            entry.tokens   = std::move(chat.tokens);
            entry.parts    = std::move(chat.parts);
            entry.marks    = std::move(chat.marks);
            entry.readable = true;
        } catch (const std::exception & e) {
            SRV_WRN("a stored chat cannot be read, its file is left alone: '%s': %s\n", name.c_str(), e.what());
        }
        res.push_back(std::move(entry));
    });

    if (!is_complete) {
        res.splice(res.end(), entries); // the others are most likely still there
        res_rows.insert(rows_files.begin(), rows_files.end());
    }
    rows_files = std::move(res_rows);

    res.sort([](const auto & a, const auto & b) {
        return a.t_used < b.t_used;
    });
    entries = std::move(res);
    return is_complete;
}

uint64_t server_chat_store::used() const {
    uint64_t res = 0;
    for (const auto & e : entries) {
        res += e.size;
    }
    for (const auto & file : rows_files) {
        res += file.second;
    }
    return res;
}

// what is free when these are deleted
uint64_t server_chat_store::size_of(const std::vector<std::string> & keys, const std::vector<server_chat_part> & kept) const {
    uint64_t res = 0;
    std::map<std::string, uint64_t> rows; // a file can be named by two of them after a crash
    for (const auto & e : entries) {
        if (std::find(keys.begin(), keys.end(), e.key()) == keys.end()) {
            continue;
        }
        res += e.size;
        for (const auto & part : e.parts) {
            const bool is_kept = std::any_of(kept.begin(), kept.end(), [&](const auto & cur) { return cur.name == part.name; });
            const auto it = rows_files.find(rows_key(e.setup, part.name));
            if (!is_kept && it != rows_files.end() && !is_named(e.setup, part.name, keys)) {
                rows[it->first] = it->second;
            }
        }
    }
    for (const auto & file : rows) {
        res += file.second;
    }
    return res;
}

bool server_chat_store::has_rows(const server_chat_entry & e) const {
    return std::all_of(e.parts.begin(), e.parts.end(), [&](const auto & part) {
        const auto it = rows_files.find(rows_key(e.setup, part.name));
        return it != rows_files.end() && it->second == part.size;
    });
}

bool server_chat_store::is_named(const std::string & setup, const std::string & name, const std::vector<std::string> & keys_except) const {
    return std::any_of(entries.begin(), entries.end(), [&](const auto & e) {
        return e.setup == setup &&
            std::any_of(e.parts.begin(), e.parts.end(), [&](const auto & part) { return part.name == name; }) &&
            std::find(keys_except.begin(), keys_except.end(), e.key()) == keys_except.end();
    });
}

void server_chat_store::remove_rows(const std::string & setup, const std::vector<server_chat_part> & parts) {
    for (const auto & part : parts) {
        if (is_named(setup, part.name, {})) {
            continue;
        }
        std::error_code ec;
        fs::remove(dir / setup / (part.name + EXT_ROWS), ec);
        if (!ec) {
            rows_files.erase(rows_key(setup, part.name)); // one that stays still takes room, it is removed at the next start
        }
    }
}

// what a crash or a damaged chat file left behind: rows that no chat names. only under the file lock, another engine could be
// about to write the chat file that names them, and only after a refresh() that got the whole list
void server_chat_store::remove_lost_rows() {
    for (auto it = rows_files.begin(); it != rows_files.end();) {
        const std::string name  = it->first.substr(it->first.size() - 16);
        const std::string setup = it->first.substr(0, it->first.size() - 17);

        // a chat file that cannot be read does not say which ones it needs
        const bool is_known = std::all_of(entries.begin(), entries.end(), [&](const auto & e) { return e.setup != setup || e.readable; });

        std::error_code ec;
        if (is_known && !is_named(setup, name, {}) && fs::remove(dir / setup / (name + EXT_ROWS), ec)) {
            it = rows_files.erase(it);
        } else {
            ++it;
        }
    }
}

std::vector<server_chat_base> server_chat_store::find_bases(const server_tokens & tokens, const std::string & conv_id) {
    std::vector<server_chat_base> res;

    // rows that are gone from the middle would move the number of every token after them
    if (!on || !config.append || tokens.hole.size() > 0) {
        return res;
    }

    std::lock_guard<std::mutex> lock_list(mutex);
    refresh();

    for (const auto & e : entries) {
        if (e.setup != config.setup || !e.readable || e.refused || e.parts.empty() || e.tokens.hole.size() > 0 || !has_rows(e)) {
            continue;
        }
        const int32_t n_common = e.tokens.get_common_prefix(tokens);
        if (!server_chat_is_same(e.meta, n_common, tokens.size(), conv_id)) {
            continue; // the other one stays on the drive, and one file belongs to one chat
        }
        for (const auto & mark : e.marks) {
            if (mark.n_tokens >= SERVER_CHAT_STORE_MIN_TOKENS && mark.n_tokens <= n_common) {
                auto parts = server_chat_cut_parts(e.parts, mark);
                if (!parts.empty()) {
                    res.push_back({ e.key(), mark, std::move(parts) });
                }
            }
        }
    }

    std::sort(res.begin(), res.end(), [](const auto & a, const auto & b) { return a.mark.n_tokens > b.mark.n_tokens; });
    return res;
}

bool server_chat_store::is_full() const {
    if (!on) {
        return false;
    }
    return last_failed ||
        (config.limit > 0 && used() >= config.limit) ||
        (size_wanted  > 0 && !server_chat_store_fits(used(), size_of(keys_replaced, parts_kept), size_wanted, config.limit, drive_free()));
}

bool server_chat_store::remove(const server_chat_entry & e) {
    std::error_code ec;
    fs::remove(path_of(e, EXT_CHAT), ec);
    if (ec) {
        SRV_WRN("a stored chat could not be deleted: '%s': %s\n", e.name.c_str(), ec.message().c_str());
        return false;
    }
    fs::remove(path_of(e, EXT_DRAFT), ec); // one that stays is removed at the next start
    return true;
}

server_chat_save_result server_chat_store::save(const server_chat & chat, uint64_t size_memory, const server_chat_files_t & write, bool retry, const server_chat_parts_write * parts) {
    const auto & tokens = chat.tokens;
    if (parts) {
        size_memory = parts->size;
    }

    if (!on || tokens.size() < (size_t) SERVER_CHAT_STORE_MIN_TOKENS) {
        return SERVER_CHAT_SKIPPED;
    }

    std::lock_guard<std::mutex> lock_files(mutex_files);

    // two engines can use the same folder. without file locks there is still the rename at the end
    common_file_lock lock((dir / ".lock").string());
    lock.acquire();

    const int64_t t_start = ggml_time_us();

    server_chat_entry entry;
    entry.setup         = config.setup;
    entry.name          = make_name(tokens);
    entry.readable      = true;
    entry.meta          = chat.meta;
    entry.meta.n_tokens = tokens.size();
    entry.meta.t_stored = to_seconds(fs::file_time_type::clock::now());
    entry.meta.n_states.clear();

    const auto packed = tokens.serialize();

    auto text         = info_to_json(entry.meta, chat.states).dump_safe();

    server_chat_file_tail tail;
    for (const auto & state : chat.states) {
        entry.meta.n_states.push_back(state->n_tokens);
        tail.size_states += state->data_tgt.size() + state->data_dft.size() + state->data_spec.size();
    }
    tail.size_spec   = chat.spec.size();
    tail.size_tokens = packed.size();
    tail.size_info   = text.size();

    uint64_t size_rest = tail.size_states + tail.size_spec + tail.size_tokens + tail.size_info + sizeof(tail);
    if (!parts) {
        size_rest += SIZE_SUMS_WHOLE;
    }

    std::vector<std::string> keys_old; // the files of this chat with fewer messages

    const auto no_room = [&](uint64_t size) {
        size_wanted   = size;
        keys_replaced = keys_old;
        parts_kept    = parts ? parts->base.parts : std::vector<server_chat_part>();
        last_failed   = false;
        if (!retry) {
            n_not_stored++;
            SRV_WRN("no room for a chat with %zu tokens (%.1f MiB), it stays in its place. nothing is deleted\n", tokens.size(), size / (1024.0 * 1024.0));
        }
        return SERVER_CHAT_FULL;
    };

    {
        std::lock_guard<std::mutex> lock_list(mutex);
        refresh();

        for (auto it = entries.begin(); it != entries.end(); ++it) {
            if (it->setup != config.setup || !it->readable) {
                continue;
            }

            const int32_t n_common = it->tokens.get_common_prefix(tokens);

            // a chat that was read again without a gap is better than the stored one with a gap
            const bool is_part = (size_t) n_common == tokens.size() && (it->tokens.hole.size() == 0 || tokens.hole.size() > 0);
            if (!it->refused && has_rows(*it) && (is_part || server_chat_is_side_job(it->meta, n_common, entry.meta.conv_id))) {
                std::error_code ec;
                it->t_used = fs::file_time_type::clock::now();
                fs::last_write_time(path_of(*it, EXT_CHAT), it->t_used, ec);
                entries.splice(entries.end(), entries, it);
                return SERVER_CHAT_KNOWN;
            }

            if (server_chat_is_same(it->meta, n_common, tokens.size(), entry.meta.conv_id)) {
                keys_old.push_back(it->key());
            }
        }

        if (parts && !parts->base.key.empty()) {
            // it could have been deleted since the caller asked for it
            const bool is_there = std::any_of(entries.begin(), entries.end(), [&](const auto & e) {
                return e.key() == parts->base.key && has_rows(e) && std::all_of(parts->base.parts.begin(), parts->base.parts.end(), [&](const auto & a) {
                    return std::any_of(e.parts.begin(), e.parts.end(), [&](const auto & b) { return a.name == b.name; });
                });
            });
            if (!is_there) {
                return SERVER_CHAT_CHANGED;
            }
        }

        if (!server_chat_store_fits(used(), size_of(keys_old, parts ? parts->base.parts : std::vector<server_chat_part>()), size_memory + size_rest, config.limit, drive_free())) {
            return no_room(size_memory + size_rest);
        }
    }

    const fs::path path_chat      = path_of(entry, EXT_CHAT);
    const fs::path path_draft     = path_of(entry, EXT_DRAFT);
    const fs::path path_chat_tmp  = path_chat.string()  + EXT_TMP;
    const fs::path path_draft_tmp = path_draft.string() + EXT_TMP;

    // with parts only
    fs::path path_rows;
    fs::path path_rows_tmp;
    uint64_t size_rows = 0;

    // of everything in the .chat file before the sums, and of the .draft file of a chat in one file
    server_chat_sum sum;
    server_chat_sum sum_draft;

    std::error_code ec;
    std::string error;
    try {
        fs::create_directories(path_chat.parent_path(), ec);

        if (parts) {
            entry.parts = parts->base.parts;
            entry.marks = parts->marks;

            if (parts->part.n0[0] < parts->part.n1[0] || parts->part.n0[1] < parts->part.n1[1]) {
                // a name that was never used: a file that a stored chat still needs is not written again
                std::string name;
                do {
                    const int64_t t[2] = { ggml_time_us(), std::chrono::system_clock::now().time_since_epoch().count() };
                    server_chat_sum id;
                    id.add(entry.name.data(), entry.name.size());
                    id.add(t, sizeof(t));
                    char hex[17];
                    snprintf(hex, sizeof(hex), "%016llx", (unsigned long long) id.get());
                    name = hex;
                    path_rows = path_chat.parent_path() / (name + EXT_ROWS);
                } while (fs::exists(path_rows, ec));

                path_rows_tmp = path_rows.string() + EXT_TMP;
                entry.parts.push_back(write_rows(path_rows_tmp, name, *parts));
                size_rows = entry.parts.back().size;
            }

            std::ofstream out(path_chat_tmp, std::ios::binary);
            const bool ok = parts->rest([&](const void * data, size_t size) {
                write_bytes(out, data, size);
                sum.add(data, size);
                return out.good();
            });
            out.close();
            if (!ok || !out.good()) {
                throw std::runtime_error("the chat memory could not be written");
            }

            json info = info_to_json(entry.meta, chat.states);
            info["parts"] = parts_to_json(entry.parts);
            info["marks"] = marks_to_json(entry.marks);

            size_rest     -= tail.size_info;
            text           = info.dump_safe();
            tail.size_info = text.size();
            tail.version   = VERSION_PARTS;
            size_rest     += tail.size_info + SIZE_SUMS_PARTS;
        } else if (!write(path_chat_tmp.string(), path_draft_tmp.string())) {
            throw std::runtime_error("the chat memory could not be written");
        }
        tail.size_memory = get_size(path_chat_tmp);
        tail.size_draft  = get_size(path_draft_tmp);

        if (!parts) {
            // the engine wrote these two files itself: they are read once more for their sums, the system still has them in RAM
            sum_file(path_chat_tmp,  tail.size_memory, sum);
            sum_file(path_draft_tmp, tail.size_draft,  sum_draft);
        }

        std::ofstream out(path_chat_tmp, std::ios::binary | std::ios::app);
        const auto add_bytes = [&](const void * data, size_t size) {
            write_bytes(out, data, size);
            sum.add(data, size);
        };
        for (const auto & state : chat.states) {
            add_bytes(state->data_tgt.data(),  state->data_tgt.size());
            add_bytes(state->data_dft.data(),  state->data_dft.size());
            add_bytes(state->data_spec.data(), state->data_spec.size());
        }
        add_bytes(chat.spec.data(), chat.spec.size());
        add_bytes(packed.data(), packed.size());
        add_bytes(text.data(), text.size());
        if (parts) {
            const uint64_t value = sum.get();
            write_bytes(out, &value, sizeof(value));
        } else {
            const uint64_t values[2] = { sum.get(), sum_draft.get() };
            write_bytes(out, values, sizeof(values));
        }
        write_bytes(out, &tail, sizeof(tail));
        out.close();
        if (!out.good() || get_size(path_chat_tmp) != tail.size_memory + size_rest) {
            throw std::runtime_error("the file could not be written");
        }
        entry.size = tail.size_memory + size_rest + tail.size_draft;

        // same as what refresh() reads from the file, a clone would also copy the media data
        llama_tokens packed_tokens(packed.size() / sizeof(llama_token));
        memcpy(packed_tokens.data(), packed.data(), packed.size());
        entry.tokens = server_tokens::deserialize(packed_tokens, config.has_mtmd);
    } catch (const std::exception & e) {
        error = e.what();
    }

    std::lock_guard<std::mutex> lock_list(mutex);

    const auto remove_tmp = [&]() {
        fs::remove(path_chat_tmp, ec);
        fs::remove(path_draft_tmp, ec);
        if (!path_rows_tmp.empty()) {
            fs::remove(path_rows_tmp, ec);
        }
    };

    // once more with what the files really take. the drive has them already
    if (error.empty() && !server_chat_store_fits(used(), size_of(keys_old, parts ? parts->base.parts : std::vector<server_chat_part>()), entry.size + size_rows, config.limit, UINT64_MAX)) {
        remove_tmp();
        return no_room(entry.size + size_rows);
    }

    if (error.empty() && size_rows > 0) {
        fs::rename(path_rows_tmp, path_rows, ec);
        if (ec) {
            error = ec.message();
        } else {
            rows_files[rows_key(entry.setup, entry.parts.back().name)] = size_rows;
        }
    }

    if (error.empty()) {
        // the draft first: when there is a chat file, then it is complete
        if (tail.size_draft > 0) {
            fs::rename(path_draft_tmp, path_draft, ec);
        } else {
            fs::remove(path_draft, ec);
        }
        if (!ec) {
            fs::rename(path_chat_tmp, path_chat, ec);
        }
        if (ec) {
            error = ec.message();
        }
    }

    if (!error.empty()) {
        remove_tmp();
        if (size_rows > 0) {
            remove_rows(entry.setup, { entry.parts.back() }); // no chat names it
        }
        size_wanted = 0;
        last_failed = true;
        n_failed++;
        n_not_stored += !retry;
        SRV_WRN("a chat with %zu tokens could not be stored, it stays in its place: %s\n", tokens.size(), error.c_str());
        if (n_failed >= SERVER_CHAT_STORE_MAX_FAILED) {
            on = false;
            SRV_WRN("the drive refused %d writes in a row, chats are not stored any more until the next start\n", n_failed);
        }
        return SERVER_CHAT_FAILED;
    }

    std::vector<server_chat_part> parts_old;
    for (auto it = entries.begin(); it != entries.end();) {
        const bool is_old = std::find(keys_old.begin(), keys_old.end(), it->key()) != keys_old.end();

        // one that cannot be deleted stays in the list, it still takes room
        if (it->key() == entry.key() || (is_old && remove(*it))) {
            parts_old.insert(parts_old.end(), it->parts.begin(), it->parts.end());
            it = entries.erase(it);
        } else {
            ++it;
        }
    }

    SRV_INF("stored a chat with %zu tokens, %.1f MiB in %.2f s, '%s'\n",
            tokens.size(), (entry.size + size_rows) / (1024.0 * 1024.0), (ggml_time_us() - t_start) / 1e6, entry.name.c_str());
    if (parts && !parts->base.key.empty()) {
        SRV_INF("the first %d tokens of it were on the drive already\n", parts->base.mark.n_tokens);
    }

    entry.t_used = fs::last_write_time(path_chat, ec);
    entries.push_back(std::move(entry));
    remove_rows(config.setup, parts_old);

    size_wanted = 0;
    last_failed = false;
    n_failed    = 0;

    return SERVER_CHAT_SAVED;
}

std::string server_chat_store::find(const server_tokens & tokens, int32_t n_have, int32_t n_ctx, bool can_cut, int32_t n_chat_max) {
    if (!on) {
        return "";
    }

    std::lock_guard<std::mutex> lock_list(mutex);

    // the main loop calls this, nothing there catches: a drive that fails must not end the engine
    try {
        refresh();
    } catch (const std::exception & e) {
        SRV_WRN("the folder for stored chats cannot be read, the chat is read again: %s\n", e.what());
        return "";
    }

    std::string res;
    int32_t n_best = n_have + SERVER_CHAT_STORE_MIN_TOKENS;

    for (const auto & e : entries) {
        if (e.setup != config.setup || !e.readable || e.refused || !has_rows(e)) {
            continue;
        }

        // the tokens in the gap take no room. a place that does not forget has room for them, or an app that does not know
        // about them: there the whole text is read again
        const int32_t n_gone = e.tokens.hole.size();
        if ((n_gone > 0 && n_chat_max == 0) || e.meta.n_tokens > std::max(n_ctx, n_chat_max) || e.meta.n_tokens - n_gone > n_ctx) {
            continue;
        }

        const int32_t n_cur = server_chat_usable(e.meta, e.tokens.get_common_prefix(tokens), tokens.size(), can_cut) - e.meta.n_tokens/SERVER_CHAT_STORE_LOAD_SHARE;
        if (n_cur >= n_best) {
            n_best = n_cur;
            res    = e.key();
        }
    }

    return res;
}

bool server_chat_store::load(const std::string & key, const server_chat_files_t & read, server_chat & chat, const server_chat_parts_read * parts) {
    if (!on || key.empty()) {
        return false;
    }

    std::lock_guard<std::mutex> lock_files(mutex_files);

    common_file_lock lock((dir / ".lock").string());
    lock.acquire();

    const int64_t t_start = ggml_time_us();

    const auto find_key = [&]() {
        return std::find_if(entries.begin(), entries.end(), [&](const auto & e) { return e.key() == key; });
    };

    fs::path path_chat;
    fs::path path_draft;
    {
        std::lock_guard<std::mutex> lock_list(mutex);
        const auto it = find_key();
        if (it == entries.end()) {
            return false;
        }
        path_chat  = path_of(*it, EXT_CHAT);
        path_draft = path_of(*it, EXT_DRAFT);
    }

    server_chat res;
    std::string error;
    try {
        // the small part first, a file that is not complete does not touch the chat memory
        const uint64_t size_memory = read_file(path_chat, get_size(path_chat), get_size(path_draft), true, true, config.has_mtmd, res);
        if (!res.parts.empty() && !parts) {
            error = "its rows are in files of their own";
        } else if (!res.parts.empty()) {
            read_parts(path_chat, size_memory, res, *parts);
        } else {
            check_whole(path_chat, path_draft);
            if (!read(path_chat.string(), path_draft.string())) {
                error = "the chat memory does not fit";
            }
        }
    } catch (const std::exception & e) {
        error = e.what();
    }

    std::lock_guard<std::mutex> lock_list(mutex);
    const auto it = find_key();

    if (!error.empty()) {
        SRV_WRN("a stored chat could not be loaded, it is read again: '%s': %s\n", key.c_str(), error.c_str());
        if (it != entries.end()) {
            it->refused = true;
        }
        return false;
    }

    if (it != entries.end()) {
        std::error_code ec;
        it->t_used = fs::file_time_type::clock::now();
        fs::last_write_time(path_chat, it->t_used, ec);
        entries.splice(entries.end(), entries, it);
    }

    SRV_INF("loaded a stored chat with %zu tokens in %.2f s, '%s'\n", res.tokens.size(), (ggml_time_us() - t_start) / 1e6, path_chat.stem().string().c_str());

    chat = std::move(res);
    return true;
}

std::shared_ptr<server_chat_job> server_chat_store::start_job(std::shared_ptr<const server_chat> chat, const std::function<server_chat_save_result()> & save) {
    if (!writes_aside(true)) {
        return nullptr;
    }
    if (job) {
        job_ended(true);
        has_ended = true; // for the requests that waited for it
    }

    auto res = std::make_shared<server_chat_job>();
    res->key           = config.setup + "-" + make_name(chat->tokens);
    res->meta          = chat->meta;
    res->meta.n_tokens = chat->tokens.size();
    for (const auto & state : chat->states) {
        res->meta.n_states.push_back(state->n_tokens);
    }
    res->chat = std::move(chat);

    // the job outlives its thread, see its destructor
    res->thread = std::thread([cur = res.get(), save]() {
        try {
            cur->result = save();
        } catch (const std::exception & e) {
            SRV_WRN("a chat could not be stored, it stays in its place: %s\n", e.what());
        }
        cur->done = true;
    });
    job = res;
    return res;
}

bool server_chat_store::job_ended(bool wait) {
    if (job && (wait || job->is_done())) {
        job->wait();
        job.reset();
        has_ended = true;
    }
    return std::exchange(has_ended, false);
}

bool server_chat_store::waits_for_job(const server_tokens & tokens, int32_t n_ctx) {
    if (!is_writing()) {
        return false;
    }
    if (server_chat_usable(job->meta, job->chat->tokens.get_common_prefix(tokens), tokens.size(), false) >= SERVER_CHAT_STORE_MIN_TOKENS) {
        return true;
    }
    // load() waits for the end of the write anyway, and nothing else would run meanwhile
    return !find(tokens, 0, n_ctx, false, INT32_MAX).empty();
}

json server_chat_store::info() {
    json chats = json::array();

    if (!on) {
        return {
            {"enabled",          false},
            {"folder",           nullptr},
            {"limit_bytes",      0},
            {"used_bytes",       0},
            {"drive_free_bytes", 0},
            {"full",             false},
            {"not_stored",       0},
            {"chats",            chats},
        };
    }

    std::lock_guard<std::mutex> lock_list(mutex);
    refresh();

    std::set<std::string> keys_in_place;
    {
        std::lock_guard<std::mutex> lock_places(mutex_places);
        for (const auto & p : places) {
            if (p.is_chat) {
                keys_in_place.insert(p.key);
            }
        }
    }

    for (const auto & e : entries) {
        const std::string key = e.key();

        json conv_id = nullptr;
        if (!e.meta.conv_id.empty()) {
            conv_id = e.meta.conv_id;
        }

        const int64_t t_used = to_seconds(e.t_used);

        uint64_t size = e.size;
        for (const auto & part : e.parts) {
            size += part.size;
        }

        chats.push_back({
            {"key",       key},
            {"conv_id",   conv_id},
            {"tokens",    e.meta.n_tokens},
            {"bytes",     size},
            {"stored",    e.meta.t_stored > 0 ? e.meta.t_stored : t_used},
            {"last_used", t_used},
            {"in_place",  keys_in_place.count(key) > 0},
        });
    }

    return {
        {"enabled",          true},
        {"folder",           dir.string()},
        {"limit_bytes",      config.limit},
        {"used_bytes",       used()},
        {"drive_free_bytes", drive_free()},
        {"full",             is_full()},
        {"not_stored",       n_not_stored},
        {"chats",            chats},
    };
}

int server_chat_store::erase(const std::string & key, const std::string & conv_id) {
    // without this check an empty id would be every chat that has none
    if (!on || key.empty() == conv_id.empty()) {
        return 0;
    }

    std::lock_guard<std::mutex> lock_files(mutex_files);

    common_file_lock lock((dir / ".lock").string());
    const bool is_alone = lock.acquire();

    std::lock_guard<std::mutex> lock_list(mutex);
    const bool is_complete = refresh();

    int  res    = 0;
    bool failed = false;
    bool has_lost = false; // a file that could not be read does not say which rows were its own
    for (auto it = entries.begin(); it != entries.end();) {
        const bool is_match = key.empty() ? it->meta.conv_id == conv_id : it->key() == key;
        if (!is_match) {
            ++it;
        } else if (remove(*it)) {
            const auto setup = it->setup;
            const auto parts = std::move(it->parts);
            has_lost = has_lost || !it->readable;
            it = entries.erase(it);
            remove_rows(setup, parts);
            res++;
        } else {
            ++it;
            failed = true;
        }
    }

    if (has_lost && is_alone && is_complete) {
        remove_lost_rows();
    }

    if (res > 0) {
        last_failed = false;
    }

    return failed ? -1 : res;
}

bool server_chat_store::full() {
    std::lock_guard<std::mutex> lock_list(mutex);
    return is_full();
}

server_chat_store::place server_chat_store::get_place(int id) {
    std::lock_guard<std::mutex> lock_places(mutex_places);
    return id >= 0 && (size_t) id < places.size() ? places[id] : place();
}

void server_chat_store::set_place(int id, place && p) {
    std::lock_guard<std::mutex> lock_places(mutex_places);
    if (id >= 0 && (size_t) id < places.size()) {
        places[id] = std::move(p);
    }
}

void server_chat_store::note_conv_id(const std::string & cmpl_id, const std::string & conv_id) {
    if (conv_id.empty()) {
        return;
    }
    std::lock_guard<std::mutex> lock_places(mutex_places);
    conv_ids.emplace_back(cmpl_id, conv_id);
    if (conv_ids.size() > MAX_CONV_IDS) {
        conv_ids.pop_front();
    }
}

std::string server_chat_store::get_conv_id(const std::string & cmpl_id, bool forget) {
    std::lock_guard<std::mutex> lock_places(mutex_places);
    const auto it = std::find_if(conv_ids.begin(), conv_ids.end(), [&](const auto & cur) { return cur.first == cmpl_id; });
    if (it == conv_ids.end()) {
        return "";
    }
    const std::string res = it->second;
    if (forget) {
        conv_ids.erase(it);
    }
    return res;
}

server_chat_store & server_chat_store_get() {
    static server_chat_store store;
    return store;
}

//
// between the store and the engine
//

// 1 = on, 0 = off, not set = the default
static bool get_switch(const char * name, bool is_on) {
    const char * value = getenv(name);
    return value == nullptr || value[0] == '\0' ? is_on : atoi(value) != 0;
}

static int get_bits(ggml_type type) {
    return 8*ggml_type_size(type) / ggml_blck_size(type);
}

void server_chat_store_open(const common_params & params, llama_context * ctx_tgt, llama_context * ctx_dft, bool has_mtmd) {
    const char * dir = getenv("AIDEV_CHAT_STORE_DIR");
    if (dir == nullptr || dir[0] == '\0') {
        return;
    }
    if (!params.slot_save_path.empty()) {
        // with this option an app can save and load the places itself (/slots). it has to find each chat in its place
        SRV_WRN("%s", "the chat store is off because --slot-save-path is set\n");
        return;
    }
    // the second rule of forgetting keeps counts that only a chat written whole carries, so its chats are written whole
    const char * rule = getenv("AIDEV_FORGET_RULE");
    static const bool whole  = rule != nullptr && std::string(rule) == "B";
    static const bool append = get_switch("AIDEV_CHAT_STORE_APPEND", STORE_APPEND_DEFAULT) && !whole;
    static const bool async  = get_switch("AIDEV_CHAT_STORE_ASYNC",  STORE_ASYNC_DEFAULT);

    const char * max_mb = getenv("AIDEV_CHAT_STORE_MAX_MB");
    const char * index  = getenv("AIDEV_IDXCACHE_TRIM");

    // the same model can be started from another folder
    common_params cur = params;
    std::error_code ec;
    if (!cur.model.path.empty()) {
        cur.model.path = fs::absolute(cur.model.path, ec).string();
    }

    std::string id = server_prompt_cache_disk_compat(cur, llama_state_seq_compat_id(ctx_tgt),
            ctx_dft ? std::optional<uint64_t>(llama_state_seq_compat_id(ctx_dft)) : std::nullopt);
    for (const ggml_type type : { params.cache_type_k, params.cache_type_v, params.speculative.draft.cache_type_k, params.speculative.draft.cache_type_v }) {
        id += std::string(" ") + ggml_type_name(type);
    }
    id += params.kv_unified ? " unified" : "";

    server_chat_store_config config;
    config.dir      = dir;
    config.limit    = max_mb ? 1024ull*1024ull*std::max(0ll, atoll(max_mb)) : 0;
    config.n_places = params.n_parallel;
    config.has_mtmd = has_mtmd;
    config.append   = append;
    config.async    = async;
    config.setup    = server_chat_store_setup(get_bits(params.cache_type_k), get_bits(params.cache_type_v), index && atoi(index),
            std::max(llama_n_rs_seq(ctx_tgt), params.speculative.need_n_rs_seq()), params.n_parallel, hash_sha256_hex(id.data(), id.size()).substr(0, 16));

    auto & store = server_chat_store_get();
    try {
        store.lora = params.lora_adapters;
        store.open(config);
    } catch (const std::exception & e) {
        SRV_WRN("the folder for stored chats cannot be used, chats are not stored: %s\n", e.what());
    }
}

void server_chat_store_on_release(int id_place, const server_task & task, bool worked) {
    auto & store = server_chat_store_get();
    if (!store.enabled()) {
        return;
    }

    const std::string conv_id = store.get_conv_id(task.params.oaicompat_cmpl_id, true);

    auto place = store.get_place(id_place);
    // a request that was cancelled before it began leaves the chat before it as it was
    if (worked) {
        place.is_chat = task.type == SERVER_TASK_TYPE_COMPLETION && task.params.cache_prompt && !task.is_child();
        place.meta    = {};
        place.job.reset(); // what a thread still writes is not this chat any more
        place.meta.conv_id = conv_id;
        place.meta.n_head  = task.n_tokens();
        for (const auto & span : task.params.message_spans.spans) {
            if (span.role == COMMON_CHAT_ROLE_USER) {
                place.meta.n_head = span.pos + span.len;
            }
        }
    }
    place.pending = place.is_chat;
    store.set_place(id_place, std::move(place));
}

// the file is flushed when it is closed, a full drive can show only then
static bool save_memory(llama_context * ctx, const std::string & path, int id) {
    const size_t n_written = llama_state_seq_save_file(ctx, path.c_str(), id, nullptr, 0);
    return n_written > 0 && get_size(path) == n_written;
}

// size: bytes of the chat memory in the file, the engine has to use all of them. SIZE_ANY = that is not checked
static constexpr uint64_t SIZE_ANY = UINT64_MAX;

static bool load_memory(llama_context * ctx, const std::string & path, int id, uint64_t size) {
    // the tokens are not in this part of the file, but without a buffer for them nothing is loaded
    llama_token token   = 0;
    size_t      n_token = 0;
    const size_t n_read = llama_state_seq_load_file(ctx, path.c_str(), id, &token, 1, &n_token);
    return n_read > 0 && (size == SIZE_ANY || n_read == size);
}

// bytes of the chat memory at the start of a .chat file, throws if the file cannot be read
static uint64_t get_file_memory_size(const std::string & path_chat) {
    server_chat_file_tail tail;
    std::ifstream in(path_chat, std::ios::binary);
    in.seekg(-(std::streamoff) sizeof(tail), std::ios::end);
    read_bytes(in, &tail, sizeof(tail));
    return tail.size_memory;
}

//
// the chat memory in parts, see llama_state_seq_rows_write() in llama.h
//

static bool write_data(const void * data, size_t size, void * user_data) {
    return (*(const server_chat_write_t *) user_data)(data, size);
}

static bool read_data(void * data, size_t size, void * user_data) {
    return (*(const server_chat_read_t *) user_data)(data, size);
}

// the check sum of the last rows before a point of the chat in a place. false: the place does not have that many tokens
static bool get_mark_sum(const server_chat_place & place, const server_chat_mark & mark, uint64_t & res) {
    server_chat_sum sum;
    server_chat_write_t add = [&](const void * data, size_t size) {
        sum.add(data, size);
        return true;
    };
    const int32_t n[2] = { mark.n_tokens, mark.n_draft };
    for (int i = 0; i < 2; i++) {
        llama_context * ctx = i == 0 ? place.ctx_tgt : place.ctx_dft;
        const int32_t n0 = std::max(0, n[i] - SERVER_CHAT_STORE_MARK_TOKENS);
        if (ctx && n0 < n[i] && llama_state_seq_rows_write(ctx, place.id, n0, n[i], write_data, &add) == 0) {
            return false;
        }
    }
    res = sum.get();
    return true;
}

// false: this chat can only be written as a whole
static bool make_parts(server_chat_store & store, const server_chat_place & place, const server_chat & chat, bool with_base, server_chat_parts_write & res) {
    const int32_t n[2] = {
        (int32_t)                 llama_state_seq_parts_tokens(place.ctx_tgt, place.id),
        (int32_t) (place.ctx_dft ? llama_state_seq_parts_tokens(place.ctx_dft, place.id) : 0),
    };
    if (chat.tokens.hole.size() > 0 || n[0] == 0 || (size_t) n[0] != chat.tokens.size() || (place.ctx_dft && n[1] == 0)) {
        return false;
    }

    // where the next store can go on: the end, and the states where the engine goes back to when the end has changed
    std::vector<int32_t> points = { n[0] };
    for (const auto & state : chat.states) {
        points.push_back(state->n_tokens);
    }
    for (const int32_t n_tokens : points) {
        server_chat_mark mark;
        mark.n_tokens = n_tokens;
        mark.n_draft  = std::min(n_tokens, n[1]);
        if (n_tokens <= 0 || n_tokens > n[0] || !get_mark_sum(place, mark, mark.sum)) {
            return false;
        }
        res.marks.push_back(mark);
    }

    if (with_base) {
        for (auto & base : store.find_bases(chat.tokens, chat.meta.conv_id)) {
            uint64_t sum = 0;
            if (base.mark.n_draft <= n[1] && get_mark_sum(place, base.mark, sum) && sum == base.mark.sum) {
                res.base = std::move(base);
                break;
            }
        }
    }

    llama_context * ctxs[2] = { place.ctx_tgt, place.ctx_dft };
    const int id = place.id;

    server_chat_part & part = res.part;
    for (int i = 0; i < 2; i++) {
        part.n0[i] = res.base.parts.empty() ? 0 : res.base.parts.back().n_use[i];
        part.n1[i] = part.n_use[i] = n[i];
        if (part.n0[i] < part.n1[i]) {
            res.size += llama_state_seq_rows_write(ctxs[i], id, part.n0[i], part.n1[i], nullptr, nullptr);
        }
        if (ctxs[i]) {
            res.size += llama_state_seq_rest_write(ctxs[i], id, nullptr, nullptr);
        }
    }

    res.rows = [ctxs, id, part](const server_chat_write_t & write) {
        for (int i = 0; i < 2; i++) {
            if (part.n0[i] < part.n1[i] && llama_state_seq_rows_write(ctxs[i], id, part.n0[i], part.n1[i], write_data, (void *) &write) == 0) {
                return false;
            }
        }
        return true;
    };
    res.rest = [ctxs, id](const server_chat_write_t & write) {
        for (int i = 0; i < 2; i++) {
            if (ctxs[i] && llama_state_seq_rest_write(ctxs[i], id, write_data, (void *) &write) == 0) {
                return false;
            }
        }
        return true;
    };
    return true;
}

static server_chat_parts_read make_parts_read(const server_chat_place & place) {
    llama_context * ctxs[2] = { place.ctx_tgt, place.ctx_dft };
    const int id = place.id;

    server_chat_parts_read res;
    res.rest = [ctxs, id](const std::vector<server_chat_part> & parts, const server_chat_read_t & read) {
        for (int i = 0; i < 2; i++) {
            if (!ctxs[i]) {
                continue;
            }
            // every token that the place says it has must get its rows
            if (llama_state_seq_rest_read(ctxs[i], id, read_data, (void *) &read) == 0 ||
                    (int32_t) llama_state_seq_parts_tokens(ctxs[i], id) != parts.back().n_use[i]) {
                return false;
            }
        }
        return true;
    };
    res.rows = [ctxs, id](const server_chat_part & part, const server_chat_read_t & read) {
        for (int i = 0; i < 2; i++) {
            if (part.n0[i] < part.n1[i] && (!ctxs[i] ||
                    llama_state_seq_rows_read(ctxs[i], id, part.n0[i], part.n1[i], part.n_use[i], read_data, (void *) &read) == 0)) {
                return false;
            }
        }
        return true;
    };
    return res;
}

//
// a copy of the chat memory in RAM, for a write on a thread of its own
//

// bytes of RAM that can still be had. on Windows also what the page file can promise
static uint64_t get_ram_free() {
#if defined(_WIN32)
    MEMORYSTATUSEX ms;
    ms.dwLength = sizeof(ms);
    return GlobalMemoryStatusEx(&ms) ? std::min(ms.ullAvailPhys, ms.ullAvailPageFile) : 0;
#elif defined(__linux__)
    std::ifstream in("/proc/meminfo");
    std::string line;
    unsigned long long kib = 0;
    while (std::getline(in, line)) {
        if (sscanf(line.c_str(), "MemAvailable: %llu", &kib) == 1) {
            break;
        }
    }
    return 1024ull*kib;
#else
    return UINT64_MAX; // not known, SERVER_CHAT_STORE_COPY_MAX is the only limit
#endif
}

// llama_state_seq_get_data() puts this in front of the memory, llama_state_seq_save_file() leaves it out: 4 bytes that say what
// follows, and the place
static constexpr uint64_t SIZE_COPY_FRONT = sizeof(uint32_t) + sizeof(llama_seq_id);

// and this is how its file starts: magic, version, number of tokens
static constexpr uint32_t FILE_START[3] = { LLAMA_STATE_SEQ_MAGIC, LLAMA_STATE_SEQ_VERSION, 0 };

bool server_chat_copy_save(const server_chat_copy & copy, const std::string & path_chat, const std::string & path_draft) {
    if (!copy.is_complete()) {
        return false;
    }
    for (int i = 0; i < 2; i++) {
        const uint8_t * data = copy.data.get() + (i == 0 ? 0 : copy.size_tgt);
        const uint64_t  size = i == 0 ? copy.size_tgt : copy.used - copy.size_tgt;
        if (i == 1 && size == 0) {
            continue; // there is no drafting part
        }
        if (size <= SIZE_COPY_FRONT) {
            return false;
        }
        const std::string & path = i == 0 ? path_chat : path_draft;
        std::ofstream out(path, std::ios::binary);
        write_bytes(out, FILE_START, sizeof(FILE_START));
        write_bytes(out, data + SIZE_COPY_FRONT, size - SIZE_COPY_FRONT);
        out.close();
        if (!out.good() || get_size(path) != sizeof(FILE_START) + size - SIZE_COPY_FRONT) {
            return false;
        }
    }
    return true;
}

void server_chat_copy_to_parts(const std::shared_ptr<const server_chat_copy> & copy, server_chat_parts_write & parts) {
    parts.rows = [copy](const server_chat_write_t & write) {
        return copy->is_complete() && write(copy->data.get(), copy->size_tgt);
    };
    parts.rest = [copy](const server_chat_write_t & write) {
        return copy->is_complete() && write(copy->data.get() + copy->size_tgt, copy->used - copy->size_tgt);
    };
}

// in bytes, 0 = the engine cannot write the chat of this place
static uint64_t get_memory_size(llama_context * ctx, int id) {
    return ctx ? llama_state_seq_get_size(ctx, id) : 0;
}

// the copy of a chat is on its way to the drive. false: there is not enough RAM or the engine cannot give the chat, the caller
// writes it directly
static bool start_copy(server_chat_store & store, const server_chat_place & place, server_chat && chat, server_chat_store::place & info) {
    const int64_t  t_start  = ggml_time_us();
    const uint64_t ram_free = store.ram_free();
    const int      id       = place.id;

    std::shared_ptr<const server_chat> cur;
    std::shared_ptr<server_chat_copy>  copy;
    std::function<server_chat_save_result()> save;

    auto parts = std::make_shared<server_chat_parts_write>();
    if (store.append() && make_parts(store, place, chat, true, *parts)) {
        if (!server_chat_copy_fits(parts->size, ram_free)) {
            return false;
        }
        copy = std::make_shared<server_chat_copy>(parts->size);
        const server_chat_write_t add = [&](const void * data, size_t size) { return copy->add(data, size); };
        if ((parts->part.n0[0] < parts->part.n1[0] || parts->part.n0[1] < parts->part.n1[1]) && !parts->rows(add)) {
            return false;
        }
        copy->size_tgt = copy->used;
        if (!parts->rest(add)) {
            return false;
        }
        server_chat_copy_to_parts(copy, *parts);

        cur  = std::make_shared<const server_chat>(std::move(chat));
        save = [&store, cur, parts]() { return store.save(*cur, 0, nullptr, false, parts.get()); };
    } else {
        const uint64_t size_tgt = get_memory_size(place.ctx_tgt, id);
        const uint64_t size_dft = get_memory_size(place.ctx_dft, id);
        if (size_tgt <= SIZE_COPY_FRONT || (place.ctx_dft && size_dft <= SIZE_COPY_FRONT) || !server_chat_copy_fits(size_tgt + size_dft, ram_free)) {
            return false;
        }
        copy = std::make_shared<server_chat_copy>(size_tgt + size_dft);
        copy->size_tgt = size_tgt;
        const uint64_t n_tgt =                 llama_state_seq_get_data(place.ctx_tgt, copy->data.get(), size_tgt, id);
        const uint64_t n_dft = place.ctx_dft ? llama_state_seq_get_data(place.ctx_dft, copy->data.get() + size_tgt, size_dft, id) : 0;
        if (n_tgt == 0 || (place.ctx_dft && n_dft == 0)) {
            return false;
        }
        copy->used = n_tgt + n_dft;
        for (const uint64_t at : { (uint64_t) 0, size_dft > 0 ? size_tgt : 0 }) {
            llama_seq_id seq_id;
            memcpy(&seq_id, copy->data.get() + at + sizeof(uint32_t), sizeof(seq_id));
            if (seq_id != id) {
                return false; // not the form that this function knows
            }
        }

        const uint64_t size_memory = size_tgt - SIZE_COPY_FRONT + sizeof(FILE_START) + (place.ctx_dft ? size_dft - SIZE_COPY_FRONT + sizeof(FILE_START) : 0);

        const auto write = [copy](const std::string & path_chat, const std::string & path_draft) {
            return server_chat_copy_save(*copy, path_chat, path_draft);
        };

        cur  = std::make_shared<const server_chat>(std::move(chat));
        save = [&store, cur, size_memory, write]() { return store.save(*cur, size_memory, write, false); };
    }

    SRV_INF("copied a chat with %zu tokens, %.1f MiB in %.2f s, it is written while the others go on\n",
            cur->tokens.size(), copy->used / (1024.0 * 1024.0), (ggml_time_us() - t_start) / 1e6);

    info.job     = store.start_job(cur, save);
    info.pending = true;
    return true;
}

// the result of save() for a chat that is written in parts, SERVER_CHAT_SKIPPED if it cannot be
static server_chat_save_result save_parts(server_chat_store & store, const server_chat_place & place, const server_chat & chat, bool retry) {
    auto res = SERVER_CHAT_SKIPPED;
    for (const bool with_base : { true, false }) {
        server_chat_parts_write parts;
        if (!make_parts(store, place, chat, with_base, parts)) {
            return SERVER_CHAT_SKIPPED;
        }
        res = store.save(chat, 0, nullptr, retry, &parts);
        if (res != SERVER_CHAT_CHANGED) {
            break;
        }
    }
    return res;
}

bool server_chat_store_put(const server_chat_place & place, bool retry, bool busy) {
    auto & store = server_chat_store_get();
    if (!store.enabled()) {
        return false;
    }
    busy = store.writes_aside(busy); // else it is written here and now

    auto info = store.get_place(place.id);
    if (info.job) {
        if (busy && !info.job->is_done()) {
            return false;
        }
        const auto res = info.job->wait();
        if (res == SERVER_CHAT_SAVED || res == SERVER_CHAT_KNOWN) {
            store.set_place(place.id, {});
            return true;
        }
        info.job.reset();
        if (res != SERVER_CHAT_CHANGED && !retry) {
            // as after a direct write that found no room or failed
            info.pending = false;
            store.set_place(place.id, std::move(info));
            return false;
        }
    }
    info.is_chat = info.is_chat && !place.prompt.tokens.empty();

    // a free place and one whose chat is never stored have nothing to wait for
    const bool has_chat = info.is_chat && are_lora_equal(place.prompt.lora, store.lora);
    if (has_chat && place.prompt.tokens.size() >= (size_t) SERVER_CHAT_STORE_MIN_TOKENS && store.is_writing()) {
        if (busy) {
            return false; // one copy in RAM at a time
        }
        store.wait_job(); // this chat could be the same one some messages later, it takes over what the thread writes
    }

    info.pending = false;
    store.set_place(place.id, server_chat_store::place(info));

    if (!has_chat) {
        return false;
    }

    try {
        server_chat chat;
        chat.meta               = info.meta;
        chat.meta.n_system      = place.prompt.n_system;
        chat.meta.last_user_pos = place.prompt.last_user_pos;
        chat.tokens             = place.prompt.tokens.clone();
        chat.states             = server_chat_pick_states(place.prompt.checkpoints);
        if (place.spec) {
            common_speculative_get_state(place.spec, place.id, chat.spec);
        }

        // with a full store there is nothing to write. it says so at once
        if (busy && chat.tokens.size() >= (size_t) SERVER_CHAT_STORE_MIN_TOKENS && !store.full()) {
            server_chat copy;
            copy.meta   = chat.meta;
            copy.tokens = chat.tokens.clone();
            copy.states = chat.states;
            copy.spec   = chat.spec;
            try {
                if (start_copy(store, place, std::move(copy), info)) {
                    store.set_place(place.id, std::move(info));
                    return false;
                }
            } catch (const std::exception & e) {
                SRV_WRN("a chat cannot be copied, it is written directly: %s\n", e.what()); // no RAM or no thread
            }
        }

        if (store.append() && chat.tokens.size() >= (size_t) SERVER_CHAT_STORE_MIN_TOKENS) {
            const auto res = save_parts(store, place, chat, retry);
            if (res == SERVER_CHAT_SAVED || res == SERVER_CHAT_KNOWN) {
                store.set_place(place.id, {});
                return true;
            }
            if (res != SERVER_CHAT_SKIPPED) {
                return false;
            }
        }

        // llama_state_seq_save_file adds its own start to what the engine counts: magic, version, number of tokens
        const uint64_t size_start = 3*sizeof(uint32_t);
        const uint64_t size_tgt   = get_memory_size(place.ctx_tgt, place.id);
        const uint64_t size_dft   = get_memory_size(place.ctx_dft, place.id);
        if (size_tgt == 0 || (place.ctx_dft && size_dft == 0)) {
            // it is the engine that cannot write this chat, that must not count as a drive that refused it
            SRV_WRN("a chat with %zu tokens cannot be stored by this engine, it stays in its place\n", chat.tokens.size());
            return false;
        }
        const uint64_t size_memory = size_start + size_tgt + (place.ctx_dft ? size_start + size_dft : 0);

        const auto res = store.save(chat, size_memory, [&](const std::string & path_chat, const std::string & path_draft) {
            return save_memory(place.ctx_tgt, path_chat, place.id) && (!place.ctx_dft || save_memory(place.ctx_dft, path_draft, place.id));
        }, retry);

        if (res != SERVER_CHAT_SAVED && res != SERVER_CHAT_KNOWN) {
            return false;
        }
    } catch (const std::exception & e) {
        SRV_WRN("a chat could not be stored, it stays in its place: %s\n", e.what());
        return false;
    }

    store.set_place(place.id, {});
    return true;
}

bool server_chat_store_goes_on(int id_place, const server_tokens & held, const server_task & task) {
    auto & store = server_chat_store_get();

    auto info = store.get_place(id_place);
    info.meta.n_tokens = held.size();

    const std::string conv_id = store.get_conv_id(task.params.oaicompat_cmpl_id, false);
    if (!info.is_chat || !server_chat_is_same(info.meta, held.get_common_prefix(task.tokens), task.tokens.size(), conv_id)) {
        return false;
    }

    // it is written when this reply has finished
    info.pending = false;
    if (info.job) {
        info.key = info.job->key; // the thread goes on, the place does not wait for it
        info.job.reset();
    }
    store.set_place(id_place, std::move(info));
    return true;
}

bool server_chat_store_waits(int id_place, int32_t n_ctx, const server_task & task) {
    auto & store = server_chat_store_get();
    if (!store.enabled()) {
        return false;
    }
    // the chat in the place is not on the drive yet
    return store.get_place(id_place).pending || store.waits_for_job(task.tokens, n_ctx);
}

bool server_chat_store_waits_for(int id_place, const server_prompt & prompt, const server_task & task) {
    auto & store = server_chat_store_get();

    // one that is written now is found by waits_for_job()
    const auto info = store.get_place(id_place);
    if (!store.enabled() || !info.pending || info.job || !task.params.cache_prompt || !are_lora_equal(prompt.lora, store.lora)) {
        return false;
    }

    server_chat_meta meta = info.meta;
    meta.n_tokens = prompt.tokens.size();
    meta.n_states.clear();
    for (const auto & state : server_chat_pick_states(prompt.checkpoints)) {
        meta.n_states.push_back(state->n_tokens);
    }
    // as in find()
    return server_chat_usable(meta, prompt.tokens.get_common_prefix(task.tokens), task.tokens.size(), false) - meta.n_tokens/SERVER_CHAT_STORE_LOAD_SHARE >= SERVER_CHAT_STORE_MIN_TOKENS;
}

bool server_chat_store_take(const server_chat_place & place, const std::string & key, const server_task & task) {
    auto & store = server_chat_store_get();

    server_chat chat;
    const server_chat_parts_read parts = make_parts_read(place); // both forms are read, whatever the switches say now
    try {
        const bool ok = store.load(key, [&](const std::string & path_chat, const std::string & path_draft) {
            // with a thread for the writes a file can come from a copy, that is checked here once more
            const uint64_t size_tgt = store.async() ? get_file_memory_size(path_chat) : SIZE_ANY;
            const uint64_t size_dft = store.async() ? get_size(path_draft)            : SIZE_ANY;
            return load_memory(place.ctx_tgt, path_chat, place.id, size_tgt) && (!place.ctx_dft || load_memory(place.ctx_dft, path_draft, place.id, size_dft));
        }, chat, &parts);
        if (!ok) {
            return false;
        }
        if (place.spec && !chat.spec.empty()) {
            common_speculative_set_state(place.spec, place.id, chat.spec);
        }
    } catch (const std::exception & e) {
        SRV_WRN("a stored chat could not be loaded, it is read again: %s\n", e.what());
        return false;
    }

    place.prompt.tokens        = std::move(chat.tokens);
    place.prompt.lora          = store.lora;
    place.prompt.n_system      = chat.meta.n_system;
    place.prompt.last_user_pos = chat.meta.last_user_pos;
    place.prompt.checkpoints   = std::move(chat.states);

    server_chat_store::place info;
    info.is_chat = true;
    if (server_chat_is_same(chat.meta, place.prompt.tokens.get_common_prefix(task.tokens), task.tokens.size(),
            store.get_conv_id(task.params.oaicompat_cmpl_id, false))) {
        info.key = key; // else it only gives its start to another chat
    }
    info.meta    = std::move(chat.meta);
    store.set_place(place.id, std::move(info));
    return true;
}

//
// between the store and the http api
//

static server_http_res_ptr make_error_response(int status, const std::string & message, error_type type) {
    auto res = std::make_unique<server_http_res>();
    res->status = status;
    res->data   = safe_json_to_str({{"error", format_error_response(message, type)}});
    return res;
}

server_http_context::handler_t server_chat_store_make_get_handler() {
    return [](const server_http_req &) -> server_http_res_ptr {
        auto res = std::make_unique<server_http_res>();
        res->data = safe_json_to_str(server_chat_store_get().info());
        return res;
    };
}

server_http_context::handler_t server_chat_store_make_delete_handler() {
    return [](const server_http_req & req) -> server_http_res_ptr {
        const std::string key     = req.get_param("key");
        const std::string conv_id = req.get_param("conv_id");
        if (key.empty() == conv_id.empty()) {
            return make_error_response(400, "Give either the key or the conv_id of a stored chat", ERROR_TYPE_INVALID_REQUEST);
        }

        const int n_erased = server_chat_store_get().erase(key, conv_id);
        if (n_erased < 0) {
            return make_error_response(500, "The file of the stored chat could not be deleted", ERROR_TYPE_SERVER);
        }
        if (n_erased == 0) {
            return make_error_response(404, "There is no such stored chat", ERROR_TYPE_NOT_FOUND);
        }

        auto res = std::make_unique<server_http_res>();
        res->status       = 204;
        res->content_type = "application/json";
        return res;
    };
}

server_chat_store_request::server_chat_store_request(const server_http_req & req, server_http_res & res, const std::string & cmpl_id) : res(res) {
    auto & store = server_chat_store_get();
    if (store.enabled()) {
        ask = server_unread_config().ask && server_ask_from_headers(req.headers);
        store.note_conv_id(cmpl_id, server_stream_conv_id_from_headers(req.headers));
    }
}

server_chat_store_request::~server_chat_store_request() {
    // at the end of the handler: for a streamed reply its headers are sent when the first text is there
    if (ask && server_chat_store_get().full()) {
        res.headers["X-Aidev-Store"] = "full";
        // without this a web page of another address does not see the header
        res.headers["Access-Control-Expose-Headers"] = "X-Aidev-Store";
    }
}
