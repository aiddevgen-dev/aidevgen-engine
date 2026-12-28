// v1.2.6: the store of finished chats (tools/server/server-chat-store.h), without a model: the rules, the folder, the
// limit, the list and the two addresses of the api. the chat memory in the files is made up here.
//
//   test-server-chat-store <folder for the test's own files>

#include "../tools/server/server-chat-store.h"
#include "../tools/server/server-unread.h"

#include "testing.h"

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>
#include <string>
#include <thread>

#if defined(_WIN32)
#    define WIN32_LEAN_AND_MEAN
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>
#endif

namespace fs = std::filesystem;

static fs::path g_root;

static const std::string ID_A = "9f3a6c0e11223344";
static const std::string ID_B = "00000000deadbeef";

constexpr uint64_t MB = 1024*1024;
constexpr uint64_t GB = 1024*MB;

static void set_env(const char * name, const char * value) {
#if defined(_WIN32)
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

// n tokens that start with `first`: two chats with another `first` have nothing in common
static llama_tokens make_tokens(int first, int n) {
    llama_tokens res;
    for (int i = 0; i < n; i++) {
        res.push_back(first + i);
    }
    return res;
}

static server_chat_state make_state(int n_tokens) {
    auto res = std::make_shared<common_prompt_checkpoint>();
    res->n_tokens = n_tokens;
    res->pos_min  = 0;
    res->pos_max  = n_tokens - 1;
    res->data_tgt.resize(1000 + n_tokens, 1);
    res->data_dft.resize(500, 2);
    res->data_spec = { 4, 5 };
    return res;
}

static server_chat make_chat(const llama_tokens & tokens, int n_head, const std::string & conv_id = "", const std::vector<int> & states = {}) {
    server_chat chat;
    chat.tokens       = server_tokens(tokens, false);
    chat.meta.n_head  = n_head;
    chat.meta.conv_id = conv_id;
    chat.spec         = { 7, 8, 9 };
    for (const int n : states) {
        chat.states.push_back(make_state(n));
    }
    return chat;
}

static bool write_file(const std::string & path, size_t size, char c) {
    std::ofstream out(path, std::ios::binary);
    out << std::string(size, c);
    return (bool) out.flush();
}

static std::string read_file(const std::string & path, size_t size) {
    std::ifstream in(path, std::ios::binary);
    std::string res(size, '\0');
    in.read(&res[0], size);
    return in ? res : "";
}

// a stand-in for the chat memory
static server_chat_files_t writer(size_t size, bool draft = true) {
    return [=](const std::string & path_chat, const std::string & path_draft) {
        return write_file(path_chat, size, 'm') && (!draft || write_file(path_draft, 100, 'd'));
    };
}

static server_chat_store_config make_config(const fs::path & dir, uint64_t limit = 0, const std::string & setup = "") {
    server_chat_store_config res;
    res.dir      = dir.string();
    res.limit    = limit;
    res.setup    = setup.empty() ? server_chat_store_setup(4, 4, true, 3, 1, ID_A) : setup;
    res.n_places = 2;
    return res;
}

static std::set<std::string> listing(const fs::path & dir) {
    std::set<std::string> res;
    for (const auto & file : fs::recursive_directory_iterator(dir)) {
        res.insert(file.path().lexically_relative(dir).generic_string());
    }
    return res;
}

static int count_files(const fs::path & dir, const std::string & ext) {
    int res = 0;
    for (const auto & file : fs::recursive_directory_iterator(dir)) {
        res += file.path().extension() == ext;
    }
    return res;
}

static fs::path new_dir(const std::string & name) {
    const fs::path res = g_root / name;
    fs::remove_all(res);
    fs::create_directories(res);
    return res;
}

//
// the rules
//

static void test_setup_name(testing & t) {
    const std::string base = server_chat_store_setup(4, 4, true, 3, 1, ID_A);
    t.assert_equal("name", std::string("k4-i1-g3-p1-") + ID_A, base);
    t.assert_equal("two precisions", std::string("k8v4-i0-g0-p2-") + ID_A, server_chat_store_setup(8, 4, false, 0, 2, ID_A));

    // each of them makes a file unusable, so each of them has its own folder
    t.assert_true("precision", base != server_chat_store_setup(16, 16, true, 3, 1, ID_A));
    t.assert_true("precision of the values", base != server_chat_store_setup(4, 8, true, 3, 1, ID_A));
    t.assert_true("index", base != server_chat_store_setup(4, 4, false, 3, 1, ID_A));
    t.assert_true("guesses", base != server_chat_store_setup(4, 4, true, 1, 1, ID_A));
    t.assert_true("places", base != server_chat_store_setup(4, 4, true, 3, 2, ID_A));
    t.assert_true("model", base != server_chat_store_setup(4, 4, true, 3, 1, ID_B));
}

static void test_fits(testing & t) {
    const uint64_t lots = 1000*GB;
    t.assert_true("no limit", server_chat_store_fits(500*GB, 0, GB, 0, lots));
    t.assert_true("exactly at the limit", server_chat_store_fits(600*MB, 0, 400*MB, 1000*MB, lots));
    t.assert_true("over the limit", !server_chat_store_fits(600*MB, 0, 400*MB + 1, 1000*MB, lots));
    t.assert_true("the old file of the chat makes room", server_chat_store_fits(1000*MB, 500*MB, 500*MB, 1000*MB, lots));
    t.assert_true("larger than the limit", !server_chat_store_fits(0, 0, 2*GB, GB, lots));
    t.assert_true("an old size that cannot be", !server_chat_store_fits(10*MB, 20*MB, GB + 1, GB, lots));

    t.assert_true("1 GiB stays free", server_chat_store_fits(0, 0, 100*MB, 0, 100*MB + GB));
    t.assert_true("less than 1 GiB would stay free", !server_chat_store_fits(0, 0, 100*MB, 0, 100*MB + GB - 1));
    t.assert_true("the old file is still there during the write", !server_chat_store_fits(500*MB, 500*MB, 500*MB, 0, GB));

    // a limit of 1 GiB and two chats of 542.8 MB
    t.assert_true("a small limit, chat 1", server_chat_store_fits(0, 0, 542800000, GB, lots));
    t.assert_true("a small limit, chat 2", !server_chat_store_fits(542800000, 0, 542800000, GB, lots));
}

static void test_same_chat(testing & t) {
    server_chat_meta m;
    m.n_tokens = 1000;
    m.n_head   = 600;

    t.assert_true("next message", server_chat_is_same(m, 1000, 1500, ""));
    t.assert_true("next message, the thinking of the last reply is left out", server_chat_is_same(m, 603, 900, ""));
    t.assert_true("the last message again", server_chat_is_same(m, 600, 800, ""));
    t.assert_true("another chat with the same start", !server_chat_is_same(m, 599, 5000, ""));
    t.assert_true("nothing in common", !server_chat_is_same(m, 0, 5000, ""));

    m.conv_id = "a";
    t.assert_true("same id", server_chat_is_same(m, 1000, 1500, "a"));
    t.assert_true("same id, an earlier message was changed", server_chat_is_same(m, 400, 700, "a"));
    t.assert_true("same id, a job with another text", !server_chat_is_same(m, 5, 700, "a"));
    t.assert_true("another id: a copy of the chat", !server_chat_is_same(m, 1000, 1500, "b"));
    t.assert_true("no id", !server_chat_is_same(m, 1000, 1500, ""));

    t.assert_true("side job", server_chat_is_side_job(m, 1000, ""));
    t.assert_true("side job, another text", !server_chat_is_side_job(m, 300, ""));
    t.assert_true("side job, it has an id", !server_chat_is_side_job(m, 1000, "b"));

    // stopped while it was read: the end of its last message is not in it
    server_chat_meta half;
    half.n_tokens = 300;
    half.n_head   = 600;
    t.assert_true("the rest of a chat that was stopped", server_chat_is_same(half, 300, 1500, ""));
    t.assert_true("not the rest of it", !server_chat_is_same(half, 299, 1500, ""));

    server_chat_meta raw;
    raw.n_tokens = 300;
    t.assert_true("no messages known", server_chat_is_same(raw, 300, 400, "") && !server_chat_is_same(raw, 299, 400, ""));

    m.conv_id.clear();
    t.assert_true("side job, the stored chat has no id", !server_chat_is_side_job(m, 1000, ""));
}

static void test_usable(testing & t) {
    server_chat_meta m;
    m.n_tokens = 1000;
    m.n_states = { 100, 700 };
    t.assert_equal("all of it", 1000, server_chat_usable(m, 1000, 1200, false));
    t.assert_equal("from the saved state", 700, server_chat_usable(m, 800, 1200, false));
    t.assert_equal("cut short or changed far back: from the first state", 100, server_chat_usable(m, 699, 1200, false));
    t.assert_equal("exactly at the first state", 100, server_chat_usable(m, 100, 1200, false));
    t.assert_equal("before the first state", 0, server_chat_usable(m, 99, 1200, false));
    t.assert_equal("the same request again", 700, server_chat_usable(m, 704, 704, false));
    t.assert_equal("one token is always read", 100, server_chat_usable(m, 700, 700, false));
    t.assert_equal("can be cut", 699, server_chat_usable(m, 699, 1200, true));
    t.assert_equal("can be cut, one token is always read", 698, server_chat_usable(m, 699, 699, true));
    m.n_states.clear();
    t.assert_equal("no saved state", 0, server_chat_usable(m, 999, 1200, false));
}

static void test_pick_states(testing & t) {
    const auto pick = [](const std::vector<int> & all) {
        std::list<server_chat_state> states;
        for (const int n : all) {
            states.push_back(make_state(n));
        }
        std::string res;
        for (const auto & state : server_chat_pick_states(states)) {
            res += std::to_string(state->n_tokens) + " ";
        }
        return res;
    };
    t.assert_equal("none", std::string(), pick({}));
    t.assert_equal("one", std::string("50 "), pick({ 50 }));
    t.assert_equal("two", std::string("50 90 "), pick({ 50, 90 }));
    t.assert_equal("the first and the newest", std::string("50 900 "), pick({ 50, 90, 200, 896, 900 }));
    t.assert_equal("the same state twice", std::string("50 "), pick({ 50, 50 }));
}

//
// the files
//

static void test_off(testing & t) {
    server_chat_store store;
    t.assert_true("no folder", !store.open(make_config("")));
    t.assert_true("off", !store.enabled());

    const json info = store.info();
    t.assert_true("enabled", !info.at("enabled").get<bool>());
    t.assert_true("full", !info.at("full").get<bool>());
    t.assert_equal("chats", (size_t) 0, info.at("chats").size());
    t.assert_equal("erase", 0, store.erase("k4-i1-g3-p1-x", ""));

    const auto chat = make_chat(make_tokens(1, 200), 100);
    t.assert_true("save", store.save(chat, 1000, writer(1000), false) == SERVER_CHAT_SKIPPED);
    t.assert_equal("find", std::string(), store.find(chat.tokens, 0, 4096, false));
}

static void test_round_trip(testing & t) {
    const fs::path dir = new_dir("round trip");

    const auto tokens = make_tokens(1000, 300);
    const auto chat   = make_chat(tokens, 200, "conv \"1\"", { 90, 196 });

    server_chat_store store;
    t.assert_true("open", store.open(make_config(dir / "chats")));
    t.assert_true("save", store.save(chat, 5000, writer(5000), false) == SERVER_CHAT_SAVED);
    t.assert_true("again", store.save(chat, 5000, writer(5000), false) == SERVER_CHAT_KNOWN);

    // what was stopped while it was read is a part of the stored chat
    t.assert_true("a part of it", store.save(make_chat(make_tokens(1000, 250), 200, "conv \"1\""), 5000, writer(5000), false) == SERVER_CHAT_KNOWN);
    t.assert_true("a short chat", store.save(make_chat(make_tokens(1, 10), 5), 5000, writer(5000), false) == SERVER_CHAT_SKIPPED);
    t.assert_equal("one chat file", 1, count_files(dir, ".chat"));
    t.assert_equal("one draft file", 1, count_files(dir, ".draft"));
    t.assert_equal("nothing half written", 0, count_files(dir, ".tmp"));

    // after a restart
    for (server_chat_store * cur : { &store, new server_chat_store() }) {
        t.assert_true("open", cur->open(make_config(dir / "chats")));

        const json info = cur->info();
        t.assert_true("enabled", info.at("enabled").get<bool>());
        t.assert_equal("one chat", (size_t) 1, info.at("chats").size());

        const json & c = info.at("chats").at(0);
        t.assert_equal("conv_id", std::string("conv \"1\""), c.at("conv_id").get<std::string>());
        t.assert_equal("tokens", 300, c.at("tokens").get<int>());
        t.assert_true("in_place", !c.at("in_place").get<bool>());
        t.assert_true("used", info.at("used_bytes").get<uint64_t>() == c.at("bytes").get<uint64_t>() && c.at("bytes").get<uint64_t>() > 5000 + 100 + 2*1500);

        const int64_t now = std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count();
        t.assert_true("stored", std::abs(c.at("stored").get<int64_t>() - now) < 60);
        t.assert_true("last_used", std::abs(c.at("last_used").get<int64_t>() - now) < 60);

        auto next = server_tokens(make_tokens(1000, 340), false);
        const std::string key = cur->find(next, 0, 4096, false);
        t.assert_equal("key", c.at("key").get<std::string>(), key);
        t.assert_true("key starts with the setup", key.rfind("k4-i1-g3-p1-" + ID_A + "-", 0) == 0);
        t.assert_equal("not worth a load", std::string(), cur->find(next, 290, 4096, false));
        t.assert_equal("too long for the place", std::string(), cur->find(next, 0, 299, false));

        server_chat got;
        bool files_ok = false;
        t.assert_true("load", cur->load(key, [&](const std::string & path_chat, const std::string & path_draft) {
            files_ok = read_file(path_chat, 5000) == std::string(5000, 'm') && read_file(path_draft, 100) == std::string(100, 'd');
            return true;
        }, got));
        t.assert_true("chat memory", files_ok);
        t.assert_true("tokens", got.tokens.get_tokens() == tokens);
        t.assert_equal("n_head", 200, got.meta.n_head);
        t.assert_true("spec", got.spec == chat.spec);
        t.assert_equal("two saved states", (size_t) 2, got.states.size());
        for (auto a = got.states.cbegin(), b = chat.states.cbegin(); a != got.states.cend() && b != chat.states.cend(); ++a, ++b) {
            t.assert_true("saved state", (*a)->n_tokens == (*b)->n_tokens && (*a)->pos_min == 0 && (*a)->pos_max == (*b)->pos_max && (*a)->id_task == -1 &&
                    (*a)->data_tgt == (*b)->data_tgt && (*a)->data_dft == (*b)->data_dft && (*a)->data_spec == (*b)->data_spec);
        }
        t.assert_true("no gap", got.tokens.hole.size() == 0);

        // an app that shortens the chat and sends it again goes on from the first state
        auto shortened = make_tokens(1000, 95);
        shortened.insert(shortened.end(), 100, 7);
        t.assert_equal("shortened", key, cur->find(server_tokens(shortened, false), 0, 4096, false));
        t.assert_equal("the file stays", 1, count_files(dir, ".chat"));
    }
}

// a chat that is longer than its chat memory, see server-forget.h: tokens 100 to 220 are gone
static void test_gap(testing & t) {
    const fs::path dir = new_dir("gap");

    auto chat = make_chat(make_tokens(1000, 300), 280, "a", { 90, 276 });
    chat.tokens.hole.lo0 = 100;
    chat.tokens.hole.lo  = 220;
    {
        server_chat_store store;
        store.open(make_config(dir));
        t.assert_true("save", store.save(chat, 1000, writer(1000), false) == SERVER_CHAT_SAVED);
        t.assert_true("again", store.save(chat, 1000, writer(1000), false) == SERVER_CHAT_KNOWN);
    }

    server_chat_store store;
    store.open(make_config(dir));
    const auto next = server_tokens(make_tokens(1000, 340), false);

    // 300 tokens, 180 of them in the chat memory
    const std::string key = store.find(next, 0, 200, false, 1000);
    t.assert_true("longer than the chat memory", !key.empty());
    t.assert_equal("the chat memory is too small", std::string(), store.find(next, 0, 179, false, 1000));
    t.assert_equal("longer than a chat may get", std::string(), store.find(next, 0, 200, false, 299));
    t.assert_equal("a place that does not forget reads the whole text again", std::string(), store.find(next, 0, 4096, false));

    server_chat got;
    t.assert_true("load", store.load(key, [](const std::string &, const std::string &) { return true; }, got));
    t.assert_equal("the whole token list", (size_t) 300, got.tokens.size());
    t.assert_equal("the gap starts", 100, got.tokens.hole.lo0);
    t.assert_equal("the gap ends", 220, got.tokens.hole.lo);
    t.assert_equal("only the new tokens are read", (size_t) 300, got.tokens.get_common_prefix(next));

    // the same text was read again without a gap: that is the better one
    t.assert_true("without a gap", store.save(make_chat(make_tokens(1000, 300), 280, "a"), 1000, writer(1000), false) == SERVER_CHAT_SAVED);
    t.assert_equal("one file", 1, count_files(dir, ".chat"));
    t.assert_true("now for every place", !store.find(next, 0, 4096, false).empty());
}

// a load costs time as well: more for a long chat
static void test_worth_it(testing & t) {
    const fs::path dir = new_dir("worth it");

    // chats with the same start of 210 tokens
    const auto with_start = [](int first, int n) {
        auto res = make_tokens(1000, 210);
        for (const llama_token token : make_tokens(first, n - 210)) {
            res.push_back(token);
        }
        return res;
    };

    server_chat_store store;
    store.open(make_config(dir));
    store.save(make_chat(with_start(100000, 40000), 39000, "long", { 200, 38996 }), 1000, writer(1000), false);

    const auto next = server_tokens(with_start(200000, 700), false);
    t.assert_equal("a long chat for a short start", std::string(), store.find(next, 0, 100000, false));

    store.save(make_chat(with_start(300000, 300), 280, "short", { 200, 276 }), 1000, writer(1000), false);
    store.save(make_chat(with_start(400000, 39000), 38000, "other", { 200, 37996 }), 1000, writer(1000), false);
    const std::string key = store.find(next, 0, 100000, false);

    server_chat got;
    t.assert_true("a short chat with the same start", store.load(key, [](const std::string &, const std::string &) { return true; }, got) && got.tokens.size() == 300);
}

static void test_replace(testing & t) {
    const fs::path dir = new_dir("replace");

    server_chat_store store;
    store.open(make_config(dir));

    store.save(make_chat(make_tokens(1000, 300), 200, "a"), 1000, writer(1000), false);
    store.save(make_chat(make_tokens(5000, 300), 200, "b"), 1000, writer(1000), false);

    // the next message, the thinking of the last reply is left out
    auto next = make_tokens(1000, 210);
    for (int i = 0; i < 300; i++) {
        next.push_back(90000 + i);
    }
    t.assert_true("next message", store.save(make_chat(next, 400, "a"), 1000, writer(1000), false) == SERVER_CHAT_SAVED);
    t.assert_equal("one file per chat", 2, count_files(dir, ".chat"));
    t.assert_equal("one draft per chat", 2, count_files(dir, ".draft"));

    // a title made from the chat: the chat stays as it is and the title is not kept
    auto title = next;
    title.insert(title.end(), 70, 7);
    t.assert_true("side job", store.save(make_chat(title, 520), 1000, writer(1000), false) == SERVER_CHAT_KNOWN);
    t.assert_equal("still two", 2, count_files(dir, ".chat"));

    // a copy of the chat has its own id
    t.assert_true("copy", store.save(make_chat(title, 520, "c"), 1000, writer(1000), false) == SERVER_CHAT_SAVED);
    t.assert_equal("three", 3, count_files(dir, ".chat"));
}

static void test_full(testing & t) {
    const fs::path dir = new_dir("full");

    server_chat_store store;
    store.open(make_config(dir, 100*1000));
    uint64_t drive_free = 100*GB;
    store.drive_free = [&]() { return drive_free; };

    const auto chat_1 = make_chat(make_tokens(1000, 300), 200, "1");
    const auto chat_2 = make_chat(make_tokens(5000, 300), 200, "2");

    t.assert_true("chat 1", store.save(chat_1, 54000, writer(54000), false) == SERVER_CHAT_SAVED);
    t.assert_true("not full", !store.full());

    bool called = false;
    const auto never = [&](const std::string &, const std::string &) { called = true; return true; };
    t.assert_true("chat 2", store.save(chat_2, 54000, never, false) == SERVER_CHAT_FULL);
    t.assert_true("nothing is written", !called);
    t.assert_true("full", store.full());
    t.assert_true("once more", store.save(chat_2, 54000, never, true) == SERVER_CHAT_FULL);

    json info = store.info();
    t.assert_true("full", info.at("full").get<bool>());
    t.assert_equal("not_stored", 1, info.at("not_stored").get<int>());
    t.assert_equal("nothing is deleted", (size_t) 1, info.at("chats").size());
    t.assert_equal("limit_bytes", 100*1000, info.at("limit_bytes").get<int>());

    // chat 1 can still be written again: its old file does not count
    t.assert_true("chat 1 goes on", store.save(make_chat(make_tokens(1000, 400), 350, "1"), 60000, writer(60000), false) == SERVER_CHAT_SAVED);
    store.save(chat_2, 54000, never, false);
    t.assert_true("full", store.full());

    t.assert_equal("delete chat 1", 1, store.erase("", "1"));
    t.assert_true("worked out again", !store.full());
    t.assert_true("chat 2 has room now", store.save(chat_2, 54000, writer(54000), true) == SERVER_CHAT_SAVED);
    t.assert_true("not full", !store.full());

    // the drive itself
    drive_free = GB;
    t.assert_true("the drive has no room", store.save(chat_1, 10, never, false) == SERVER_CHAT_FULL);
    t.assert_true("full", store.full());
    drive_free = 2*GB;
    t.assert_true("room was made on the drive", !store.full());
}

// what counts is what the files take on the drive, not what was said before the write
static void test_real_size(testing & t) {
    const fs::path dir = new_dir("real size");

    const auto size_on_drive = [&]() {
        uint64_t res = 0;
        for (const auto & file : fs::recursive_directory_iterator(dir)) {
            if (file.is_regular_file() && file.path().filename() != ".lock") {
                res += file.file_size();
            }
        }
        return res;
    };

    server_chat_store store;
    store.open(make_config(dir, 100*1000));

    // two saved states, a drafting state, tokens and a draft file: all of it counts
    t.assert_true("save", store.save(make_chat(make_tokens(1000, 300), 200, "1", { 90, 196 }), 40000, writer(40000), false) == SERVER_CHAT_SAVED);
    t.assert_equal("used", size_on_drive(), store.info().at("used_bytes").get<uint64_t>());
    t.assert_true("more than the chat memory", size_on_drive() > 40000 + 2*1502 + 300*4);

    // the file is larger than it was said to be
    const uint64_t before = size_on_drive();
    t.assert_true("no room for the real size", store.save(make_chat(make_tokens(5000, 300), 200, "2"), 10, writer(70000), false) == SERVER_CHAT_FULL);
    t.assert_equal("nothing is left of it", before, size_on_drive());
    t.assert_true("full", store.full());
    t.assert_equal("not_stored", 1, store.info().at("not_stored").get<int>());

    // files of another engine in the same folder count too
    fs::create_directories(dir / server_chat_store_setup(16, 16, false, 0, 2, ID_B));
    write_file((dir / server_chat_store_setup(16, 16, false, 0, 2, ID_B) / "0011223344556677.chat").string(), 90000, 'x');
    t.assert_equal("used, all sub-folders", size_on_drive(), store.info().at("used_bytes").get<uint64_t>());
    t.assert_true("over the limit", store.info().at("full").get<bool>());
}

static void test_failed(testing & t) {
    const fs::path dir = new_dir("failed");

    server_chat_store store;
    store.open(make_config(dir));

    const auto refuse = [](const std::string & path_chat, const std::string &) {
        write_file(path_chat, 100, 'x'); // ends short
        return false;
    };

    const auto chat = make_chat(make_tokens(1000, 300), 200);
    t.assert_true("1", store.save(chat, 1000, refuse, false) == SERVER_CHAT_FAILED);
    t.assert_true("counts as full", store.full());
    t.assert_equal("nothing half written", 0, count_files(dir, ".tmp") + count_files(dir, ".chat") + count_files(dir, ".draft"));
    t.assert_true("2", store.save(chat, 1000, [](const std::string &, const std::string &) -> bool { throw std::runtime_error("drive is gone"); }, true) == SERVER_CHAT_FAILED);
    t.assert_true("a write that works", store.save(chat, 1000, writer(1000), true) == SERVER_CHAT_SAVED);
    t.assert_true("not full", !store.full());

    const auto chat_2 = make_chat(make_tokens(5000, 300), 200);
    store.save(chat_2, 1000, refuse, false);
    store.save(chat_2, 1000, refuse, true);
    t.assert_true("still on", store.enabled());
    store.save(chat_2, 1000, refuse, true);
    t.assert_true("off after three in a row", !store.enabled());
    t.assert_true("not full any more", !store.full());
    t.assert_equal("the stored chat is still there", 1, count_files(dir, ".chat"));
}

static void test_refused_load(testing & t) {
    const fs::path dir = new_dir("refused");

    server_chat_store store;
    store.open(make_config(dir));
    store.save(make_chat(make_tokens(1000, 300), 200), 1000, writer(1000), false);

    const auto next = server_tokens(make_tokens(1000, 340), false);
    const std::string key = store.find(next, 0, 4096, false);

    server_chat got;
    t.assert_true("refused", !store.load(key, [](const std::string &, const std::string &) { return false; }, got));
    t.assert_equal("the file stays", 1, count_files(dir, ".chat"));
    t.assert_equal("not tried again", std::string(), store.find(next, 0, 4096, false));
    t.assert_equal("still in the list", (size_t) 1, store.info().at("chats").size());

    // the chat was read again, its new file takes the place of the refused one
    t.assert_true("written again", store.save(make_chat(make_tokens(1000, 400), 350), 1000, writer(1000), false) == SERVER_CHAT_SAVED);
    t.assert_equal("one file", 1, count_files(dir, ".chat"));

    // cut short by something else
    for (const auto & file : fs::recursive_directory_iterator(dir)) {
        if (file.path().extension() == ".chat") {
            fs::resize_file(file.path(), 700);
        }
    }
    server_chat_store after;
    t.assert_true("open", after.open(make_config(dir)));
    t.assert_true("it still takes room", after.info().at("used_bytes").get<uint64_t>() >= 700);
    t.assert_equal("the file stays", 1, count_files(dir, ".chat"));
    t.assert_equal("it is not loaded", std::string(), after.find(server_tokens(make_tokens(1000, 440), false), 0, 4096, false));

    // it is in the list without tokens, so that the person can get its room back
    t.assert_equal("in the list", (size_t) 1, after.info().at("chats").size());
    t.assert_equal("no tokens", 0, after.info().at("chats").at(0).at("tokens").get<int>());
    t.assert_equal("deleted", 1, after.erase(after.info().at("chats").at(0).at("key").get<std::string>(), ""));
    t.assert_equal("no file is left", 0, count_files(dir, ".chat") + count_files(dir, ".draft"));
    t.assert_true("no chat", !after.load("k4-i1-g3-p1-" + ID_A + "-0000000000000000", [](const std::string &, const std::string &) { return true; }, got));
}

// a byte that changed on the drive after the file was written. the sizes and the end of the file are still right, only the
// check sums can tell. `at` < 0: counted from the end of the file
static void test_damaged(testing & t) {
    const auto find_file = [](const fs::path & dir, const std::string & ext) {
        for (const auto & file : fs::recursive_directory_iterator(dir)) {
            if (file.path().extension() == ext) {
                return file.path();
            }
        }
        return fs::path();
    };
    const auto flip = [](const fs::path & path, int64_t at) {
        const int64_t size = (int64_t) fs::file_size(path);
        at = at < 0 ? size + at : at;
        std::fstream f(path, std::ios::binary | std::ios::in | std::ios::out);
        char c = 0;
        f.seekg(at);
        f.read(&c, 1);
        c ^= 0x40;
        f.seekp(at);
        f.write(&c, 1);
        return (bool) f.flush() && at >= 0 && at < size;
    };

    const int64_t size_tail = 56;
    const int64_t size_sums = 16;

    struct damage {
        const char * name;
        const char * ext;
        int64_t      at;
    };
    const std::vector<damage> cases = {
        { "first byte of the chat memory",  ".chat",  0 },
        { "middle of the chat memory",      ".chat",  2500 },
        { "last byte of the chat memory",   ".chat",  4999 },
        { "a saved state",                  ".chat",  5000 + 700 },
        { "the sum of the chat file",       ".chat",  -(size_tail + size_sums) },
        { "the sum of the guesses",         ".chat",  -(size_tail + 1) },
        { "first byte of the guesses",      ".draft", 0 },
        { "last byte of the guesses",       ".draft", -1 },
    };

    const auto tokens = make_tokens(1000, 300);
    const auto next   = server_tokens(make_tokens(1000, 340), false);

    for (const auto & cur : cases) {
        const fs::path dir = new_dir(std::string("damaged ") + cur.name);

        server_chat_store store;
        store.open(make_config(dir));
        t.assert_true(std::string(cur.name) + ": save", store.save(make_chat(tokens, 200, "a", { 90, 196 }), 5000, writer(5000), false) == SERVER_CHAT_SAVED);

        // the file as it was written loads, in a store of its own so that the one under test has not loaded it before
        {
            server_chat_store whole;
            whole.open(make_config(dir));
            server_chat got;
            t.assert_true(std::string(cur.name) + ": loads before the damage", whole.load(whole.find(next, 0, 4096, false), [](const std::string &, const std::string &) { return true; }, got));
        }

        const uint64_t size_before = fs::file_size(find_file(dir, ".chat")) + fs::file_size(find_file(dir, ".draft"));
        t.assert_true(std::string(cur.name) + ": one byte changed", flip(find_file(dir, cur.ext), cur.at));
        t.assert_true(std::string(cur.name) + ": the sizes are as before", fs::file_size(find_file(dir, ".chat")) + fs::file_size(find_file(dir, ".draft")) == size_before);

        // the engine that wrote it, and one that starts on the folder afterwards
        for (server_chat_store * engine : { &store, new server_chat_store() }) {
            engine->open(make_config(dir));

            const std::string key = engine->find(next, 0, 4096, false);
            t.assert_true(std::string(cur.name) + ": it is found, its end is right", !key.empty());

            bool touched = false;
            server_chat got;
            t.assert_true(std::string(cur.name) + ": not loaded", !engine->load(key, [&](const std::string &, const std::string &) {
                touched = true;
                return true;
            }, got));
            t.assert_true(std::string(cur.name) + ": the chat memory was not touched", !touched);
            t.assert_equal(std::string(cur.name) + ": not tried again", std::string(), engine->find(next, 0, 4096, false));
            t.assert_equal(std::string(cur.name) + ": the file stays", 1, count_files(dir, ".chat"));
        }

        // the chat was read again: its new file takes the place of the damaged one and loads
        t.assert_true(std::string(cur.name) + ": written again", store.save(make_chat(make_tokens(1000, 340), 300, "a", { 90, 196 }), 5000, writer(5000), false) == SERVER_CHAT_SAVED);
        t.assert_equal(std::string(cur.name) + ": one file", 1, count_files(dir, ".chat"));
        server_chat got;
        t.assert_true(std::string(cur.name) + ": the new file loads", store.load(store.find(server_tokens(make_tokens(1000, 380), false), 0, 4096, false),
                [](const std::string &, const std::string &) { return true; }, got));
    }

    // without a drafting part there is no .draft file: its sum is the one of nothing, and a file that appears there is noticed
    {
        const fs::path dir = new_dir("damaged no draft");
        server_chat_store store;
        store.open(make_config(dir));
        t.assert_true("no draft: save", store.save(make_chat(tokens, 200), 5000, writer(5000, false), false) == SERVER_CHAT_SAVED);
        t.assert_equal("no draft: no file", 0, count_files(dir, ".draft"));
        server_chat got;
        t.assert_true("no draft: loads", store.load(store.find(next, 0, 4096, false), [](const std::string &, const std::string &) { return true; }, got));
        t.assert_true("no draft: byte changed", flip(find_file(dir, ".chat"), 100));
        t.assert_true("no draft: not loaded", !store.load(store.find(next, 0, 4096, false), [](const std::string &, const std::string &) { return true; }, got));
    }

    // a file as the builds before the check sums wrote it (version 2, no sums): it cannot be told from a damaged one, so it is
    // listed without tokens and never loaded
    {
        const fs::path dir = new_dir("damaged old form");
        {
            server_chat_store store;
            store.open(make_config(dir));
            store.save(make_chat(tokens, 200), 5000, writer(5000), false);
        }
        const fs::path path = find_file(dir, ".chat");
        std::string all = read_file(path.string(), fs::file_size(path));
        t.assert_true("old form: read", all.size() > (size_t) (size_tail + size_sums));
        all.erase(all.size() - size_tail - size_sums, size_sums);
        const uint32_t version_old = 2;
        memcpy(&all[all.size() - 8], &version_old, sizeof(version_old));
        {
            std::ofstream out(path, std::ios::binary);
            out << all;
        }

        server_chat_store after;
        t.assert_true("old form: open", after.open(make_config(dir)));
        t.assert_equal("old form: not found", std::string(), after.find(next, 0, 4096, false));
        t.assert_equal("old form: in the list", (size_t) 1, after.info().at("chats").size());
        t.assert_equal("old form: without tokens", 0, after.info().at("chats").at(0).at("tokens").get<int>());
        t.assert_equal("old form: the file stays", 1, count_files(dir, ".chat"));
    }
}

static void test_other_setup(testing & t) {
    const fs::path dir = new_dir("setups");

    const auto next = server_tokens(make_tokens(1000, 340), false);

    server_chat_store one_place;
    one_place.open(make_config(dir, 0, server_chat_store_setup(4, 4, true, 3, 1, ID_A)));
    one_place.save(make_chat(make_tokens(1000, 300), 200, "a"), 1000, writer(1000), false);

    server_chat_store two_places;
    two_places.open(make_config(dir, 0, server_chat_store_setup(4, 4, true, 3, 2, ID_A)));
    t.assert_equal("a chat of another setup is not found", std::string(), two_places.find(next, 0, 4096, false));
    t.assert_equal("but it is in the list", (size_t) 1, two_places.info().at("chats").size());
    t.assert_true("and it is not touched", two_places.save(make_chat(make_tokens(1000, 300), 200, "a"), 1000, writer(1000), false) == SERVER_CHAT_SAVED);
    t.assert_equal("two files", 2, count_files(dir, ".chat"));

    // the other engine sees what this one has written
    t.assert_equal("both in the list", (size_t) 2, one_place.info().at("chats").size());
    t.assert_true("found with its own setup", !one_place.find(next, 0, 4096, false).empty());
    t.assert_equal("both deleted by the id", 2, one_place.erase("", "a"));
    t.assert_equal("no file is left", 0, count_files(dir, ".chat") + count_files(dir, ".draft"));
}

static void test_crash_rests(testing & t) {
    const fs::path dir = new_dir("crash");
    const std::string setup = server_chat_store_setup(4, 4, true, 3, 1, ID_A);

    fs::create_directories(dir / setup);
    fs::create_directories(dir / "holiday");
    for (const char * name : { "0011223344556677.chat.tmp", "0011223344556677.draft.tmp", "0011223344556677.draft", "notes.tmp", "notes.draft" }) {
        write_file((dir / setup / name).string(), 10, 'x');
    }
    write_file((dir / "holiday" / "0011223344556677.chat.tmp").string(), 10, 'x');

    server_chat_store store;
    store.open(make_config(dir));

    const auto left = listing(dir);
    t.assert_true("half written files are gone", !left.count(setup + "/0011223344556677.chat.tmp") && !left.count(setup + "/0011223344556677.draft.tmp"));
    t.assert_true("a draft without its chat is gone", !left.count(setup + "/0011223344556677.draft"));
    t.assert_true("other files stay", left.count(setup + "/notes.tmp") && left.count(setup + "/notes.draft") && left.count("holiday/0011223344556677.chat.tmp"));
}

// a person can put anything into the folder: a name that this PC cannot write as plain text is not ours
static void test_other_names(testing & t) {
    const fs::path dir   = new_dir("names");
    const fs::path setup = dir / server_chat_store_setup(4, 4, true, 3, 1, ID_A);

    server_chat_store store;
    store.open(make_config(dir));
    store.save(make_chat(make_tokens(1000, 300), 200, "a"), 1000, writer(1000), false);

#if defined(_WIN32)
    // half of a character that needs two of them: Windows takes it as a name, no code page has it
    const std::vector<std::wstring> names = { L"\u4e2d\u6587", std::wstring(1, (wchar_t) 0xd800) };
#else
    const std::vector<std::string> names = { "\xe4\xb8\xad\xe6\x96\x87", "\xff" };
#endif
    for (const auto & name : names) {
        fs::create_directories(dir / name);
        std::ofstream(setup / name) << "x";
    }

    const auto next = server_tokens(make_tokens(1000, 340), false);
    t.assert_true("find", !store.find(next, 0, 4096, false).empty());
    t.assert_equal("list", (size_t) 1, store.info().at("chats").size());
    t.assert_true("save", store.save(make_chat(make_tokens(5000, 300), 200, "b"), 1000, writer(1000), false) == SERVER_CHAT_SAVED);
    t.assert_equal("delete", 1, store.erase("", "a"));

    server_chat_store after;
    t.assert_true("open", after.open(make_config(dir)));
    for (const auto & name : names) {
        t.assert_true("they stay", fs::exists(dir / name) && fs::exists(setup / name));
    }
}

// the folder cannot be listed for a moment: nothing ends, and the chats are not forgotten
static void test_drive_away(testing & t) {
    const fs::path dir = new_dir("away");

    server_chat_store store;
    store.open(make_config(dir / "chats"));
    store.save(make_chat(make_tokens(1000, 300), 200, "a"), 1000, writer(1000), false);
    const auto next = server_tokens(make_tokens(1000, 340), false);

    fs::rename(dir / "chats", dir / "gone");
    store.find(next, 0, 4096, false);
    store.info();

    fs::rename(dir / "gone", dir / "chats");
    t.assert_true("found again", !store.find(next, 0, 4096, false).empty());
    t.assert_equal("in the list again", (size_t) 1, store.info().at("chats").size());
}

static void test_order(testing & t) {
    const fs::path dir = new_dir("order");

    server_chat_store store;
    store.open(make_config(dir));
    for (int i = 1; i <= 3; i++) {
        store.save(make_chat(make_tokens(i*10000, 300), 200, std::to_string(i)), 1000, writer(1000), false);
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }

    server_chat got;
    store.load(store.find(server_tokens(make_tokens(10000, 340), false), 0, 4096, false), [](const std::string &, const std::string &) { return true; }, got);

    std::string order;
    const json info = store.info();
    for (size_t i = 0; i < info.at("chats").size(); i++) {
        order += info.at("chats").at(i).at("conv_id").get<std::string>();
    }
    t.assert_equal("the one used longest ago first", std::string("231"), order);
}

static void test_places(testing & t) {
    const fs::path dir = new_dir("places");

    server_chat_store store;
    store.open(make_config(dir));
    store.save(make_chat(make_tokens(1000, 300), 200, "a"), 1000, writer(1000), false);
    const std::string key = store.info().at("chats").at(0).at("key").get<std::string>();

    server_chat_store::place p;
    p.is_chat = true;
    p.key     = key;
    store.set_place(1, std::move(p));
    t.assert_true("in place", store.info().at("chats").at(0).at("in_place").get<bool>());
    t.assert_equal("may still be deleted", 1, store.erase(key, ""));
    t.assert_true("the place keeps its chat", store.get_place(1).is_chat);
    t.assert_true("a place that does not exist", !store.get_place(7).is_chat);

    store.note_conv_id("cmpl-1", "conv-1");
    t.assert_equal("conversation id", std::string("conv-1"), store.get_conv_id("cmpl-1", false));
    t.assert_equal("read once", std::string("conv-1"), store.get_conv_id("cmpl-1", true));
    t.assert_equal("then forgotten", std::string(), store.get_conv_id("cmpl-1", true));
    for (int i = 0; i < 100000; i++) {
        store.note_conv_id("many-" + std::to_string(i), "x");
    }
    t.assert_equal("requests that never ran do not pile up", std::string(), store.get_conv_id("many-0", false));
    t.assert_equal("the newest are kept", std::string("x"), store.get_conv_id("many-99999", false));
}

//
// the api
//

static server_http_res_ptr call(const server_http_context::handler_t & handler, const std::map<std::string, std::string> & params) {
    static const std::function<bool()> should_stop = []() { return false; };
    const server_http_req req = { params, {}, "/v1/stored-chats", "", "", {}, should_stop };
    return handler(req);
}

static void test_api(testing & t) {
    const fs::path parent = new_dir("api");
    const fs::path dir    = parent / "chats";

    const auto get = server_chat_store_make_get_handler();
    const auto del = server_chat_store_make_delete_handler();

    // no store
    t.assert_equal("GET without a store", 200, call(get, {})->status);
    t.assert_true("enabled", !json::parse(call(get, {})->data).at("enabled").get<bool>());
    t.assert_equal("DELETE without a store", 404, call(del, { { "key", "x" } })->status);

    server_chat_store & store = server_chat_store_get();
    store.open(make_config(dir));
    store.save(make_chat(make_tokens(1000, 300), 200, "a"), 1000, writer(1000), false);
    std::this_thread::sleep_for(std::chrono::milliseconds(20)); // the list is in the order of the file times
    store.save(make_chat(make_tokens(5000, 300), 200), 1000, writer(1000), false);

    // a file that a path made from the request would reach
    fs::create_directories(parent / "x");
    write_file((parent / "x.chat").string(), 10, 'x');
    write_file((dir / "x.chat").string(), 10, 'x');

    const auto before = listing(parent);

    const json info = json::parse(call(get, {})->data);
    for (const char * field : { "enabled", "folder", "limit_bytes", "used_bytes", "drive_free_bytes", "full", "not_stored", "chats" }) {
        t.assert_true(field, info.contains(field));
    }
    t.assert_equal("folder", dir.string(), info.at("folder").get<std::string>());
    t.assert_equal("two chats", (size_t) 2, info.at("chats").size());
    t.assert_true("no id", info.at("chats").at(1).at("conv_id").is_null());

    const std::string key_1 = info.at("chats").at(0).at("key").get<std::string>();
    const std::string key_2 = info.at("chats").at(1).at("key").get<std::string>();

    for (const std::string key : { "unknown", "..\\..\\x", "../../x", "../x", "x", "C:\\x", "C:/x", "\\\\pc\\x", "..", ".", "*", "a" }) {
        const auto res = call(del, { { "key", key } });
        t.assert_equal("unknown key " + key, 404, res->status);
        t.assert_equal("type", std::string("not_found_error"), json::parse(res->data).at("error").at("type").get<std::string>());
    }
    for (const std::string & key : { key_1 + ".chat", key_1 + "/", "../chats/" + key_1, key_1.substr(1) }) {
        t.assert_equal("almost a key " + key, 404, call(del, { { "key", key } })->status);
    }
    t.assert_equal("unknown id", 404, call(del, { { "conv_id", "..\\x" } })->status);
    t.assert_equal("a key is not an id", 404, call(del, { { "conv_id", key_1 } })->status);

    for (const std::map<std::string, std::string> & params : std::vector<std::map<std::string, std::string>> {
            {}, { { "key", "" } }, { { "key", key_1 }, { "conv_id", "a" } } }) {
        const auto res = call(del, params);
        t.assert_equal("neither or both", 400, res->status);
        t.assert_equal("type", std::string("invalid_request_error"), json::parse(res->data).at("error").at("type").get<std::string>());
    }
    t.assert_true("no file was touched", listing(parent) == before);

    t.assert_equal("by id", 204, call(del, { { "conv_id", "a" } })->status);
    t.assert_equal("only that chat", (size_t) 1, json::parse(call(get, {})->data).at("chats").size());
    t.assert_equal("by id again", 404, call(del, { { "conv_id", "a" } })->status);
    t.assert_equal("by key", 204, call(del, { { "key", key_2 } })->status);
    t.assert_equal("empty", (size_t) 0, json::parse(call(get, {})->data).at("chats").size());
    t.assert_true("files that are not ours stay", fs::exists(parent / "x.chat") && fs::exists(dir / "x.chat"));
}

static void test_reply_header(testing & t) {
    server_chat_store & store = server_chat_store_get();
    store.open(make_config(new_dir("header"), 1000));

    static const std::function<bool()> should_stop = []() { return false; };
    const auto header = [&](const std::map<std::string, std::string> & headers) {
        const server_http_req req = { {}, headers, "/v1/chat/completions", "", "", {}, should_stop };
        server_http_res res;
        { server_chat_store_request cur(req, res, "cmpl-h"); }
        const auto it = res.headers.find("X-Aidev-Store");
        return it == res.headers.end() ? std::string("none") : it->second;
    };

    // a web page of another address only sees the header when it is named here
    const auto is_shown = [&](const std::map<std::string, std::string> & headers) {
        const server_http_req req = { {}, headers, "/v1/chat/completions", "", "", {}, should_stop };
        server_http_res res;
        { server_chat_store_request cur(req, res, "cmpl-s"); }
        const auto it = res.headers.find("Access-Control-Expose-Headers");
        return it != res.headers.end() && it->second == "X-Aidev-Store";
    };

    t.assert_equal("room", std::string("none"), header({ { "X-Aidev-Ask", "1" } }));
    t.assert_true("room, nothing to show", !is_shown({ { "X-Aidev-Ask", "1" } }));

    store.save(make_chat(make_tokens(1000, 300), 200), 5000, writer(5000), false);
    t.assert_equal("full", std::string("full"), header({ { "X-Aidev-Ask", "1" } }));
    t.assert_equal("full, any case", std::string("full"), header({ { "x-aidev-ask", "1" } }));
    t.assert_true("full, a web page sees it", is_shown({ { "X-Aidev-Ask", "1" } }));
    t.assert_equal("no header", std::string("none"), header({}));
    t.assert_true("no header, nothing to show", !is_shown({}));
    t.assert_equal("another value", std::string("none"), header({ { "X-Aidev-Ask", "0" } }));

    server_unread_config().ask = false;
    t.assert_equal("AIDEV_ASK=0", std::string("none"), header({ { "X-Aidev-Ask", "1" } }));
    server_unread_config().ask = true;

    header({ { "X-Conversation-Id", "c9" } });
    t.assert_equal("conversation id", std::string("c9"), store.get_conv_id("cmpl-h", true));
}

// an app that saves and loads the places itself (/slots, only with --slot-save-path) finds every chat in its place
static void test_slot_save_path(testing & t) {
    const fs::path dir = new_dir("slot save path");
    set_env("AIDEV_CHAT_STORE_DIR", (dir / "chats").string().c_str());

    server_chat_store_get().open(make_config(""));

    common_params params;
    params.slot_save_path = dir.string();
    server_chat_store_open(params, nullptr, nullptr, false);
    t.assert_true("off", !server_chat_store_get().enabled());
    t.assert_true("no folder is made", !fs::exists(dir / "chats"));

    set_env("AIDEV_CHAT_STORE_DIR", "");
}

//
// a store writes only what is new (AIDEV_CHAT_STORE_APPEND)
//

// a stand-in for the chat memory of a place: the rows of a token are made of the token and of `seed`, which changes when the
// place has read it again. the drafting part is one token behind
struct test_memory {
    llama_tokens tokens;
    std::vector<int> seeds;

    test_memory(const llama_tokens & tokens, int seed = 1) : tokens(tokens), seeds(tokens.size(), seed) {}

    int32_t size(int part) const { return (int32_t) tokens.size() - part; }

    std::string rows(int part, int32_t n0, int32_t n1) const {
        std::string res;
        for (int32_t i = n0; i < n1; i++) {
            res += std::to_string(tokens[i]) + "/" + std::to_string(seeds[i]) + (part == 0 ? "/model;" : "/draft;");
            res.resize((res.size() + 31)/32*32, ' ');
        }
        return res;
    }

    // the chat goes back to n tokens and goes on with others
    void go_on(int32_t n, const llama_tokens & more, int seed) {
        tokens.resize(n);
        seeds.resize(n);
        tokens.insert(tokens.end(), more.begin(), more.end());
        seeds.resize(tokens.size(), seed);
    }

    server_chat_mark mark(int32_t n_tokens, int32_t n_draft = -1) const {
        server_chat_mark res;
        res.n_tokens = n_tokens;
        res.n_draft  = n_draft >= 0 ? n_draft : std::min(n_tokens, size(1));
        server_chat_sum sum;
        for (int i = 0; i < 2; i++) {
            const int32_t n = i == 0 ? res.n_tokens : res.n_draft;
            const auto text = rows(i, std::max(0, n - SERVER_CHAT_STORE_MARK_TOKENS), n);
            sum.add(text.data(), text.size());
        }
        res.sum = sum.get();
        return res;
    }
};

static const std::string REST = "everything else of the chat memory";

static server_chat_parts_write make_parts_write(server_chat_store & store, const server_chat & chat, const test_memory & memory) {
    server_chat_parts_write res;
    res.marks.push_back(memory.mark(memory.size(0)));
    for (const auto & state : chat.states) {
        res.marks.push_back(memory.mark(state->n_tokens));
    }
    for (const auto & base : store.find_bases(chat.tokens, chat.meta.conv_id)) {
        if (memory.mark(base.mark.n_tokens, base.mark.n_draft).sum == base.mark.sum) {
            res.base = base;
            break;
        }
    }
    std::string rows;
    for (int i = 0; i < 2; i++) {
        res.part.n0[i] = res.base.parts.empty() ? 0 : res.base.parts.back().n_use[i];
        res.part.n1[i] = res.part.n_use[i] = memory.size(i);
        rows += memory.rows(i, res.part.n0[i], res.part.n1[i]);
    }
    res.size = rows.size() + REST.size();
    res.rows = [rows](const server_chat_write_t & write) { return write(rows.data(), 40) && write(rows.data() + 40, rows.size() - 40); };
    res.rest = [](const server_chat_write_t & write) { return write(REST.data(), REST.size()); };
    return res;
}

static server_chat_save_result save_in_parts(server_chat_store & store, const server_chat & chat, const test_memory & memory, bool retry = false) {
    const auto parts = make_parts_write(store, chat, memory);
    return store.save(chat, 0, nullptr, retry, &parts);
}

// loads the longest stored chat for these tokens. false: there is none, or it was refused
static bool load_in_parts(server_chat_store & store, const llama_tokens & next, server_chat & chat, std::string & rows_model, std::string & rows_draft) {
    std::string rows[2];

    server_chat_parts_read read;
    read.rest = [&](const std::vector<server_chat_part> &, const server_chat_read_t & get) {
        std::string text(REST.size(), '\0');
        return get(&text[0], text.size()) && text == REST;
    };
    read.rows = [&](const server_chat_part & part, const server_chat_read_t & get) {
        for (int i = 0; i < 2; i++) {
            std::string text(32*(part.n_use[i] - part.n0[i]), '\0');
            if ((!text.empty() && !get(&text[0], text.size())) || (part.n1[i] > part.n_use[i] && !get(nullptr, 32*(part.n1[i] - part.n_use[i])))) {
                return false;
            }
            rows[i] += text;
        }
        return true;
    };

    const std::string key = store.find(server_tokens(next, false), 0, 100000, false);
    const bool res = store.load(key, [](const std::string &, const std::string &) { return false; }, chat, &read);
    rows_model = rows[0];
    rows_draft = rows[1];
    return res;
}

static bool loads_as(server_chat_store & store, const test_memory & memory) {
    auto next = memory.tokens;
    next.insert(next.end(), 40, 7);
    server_chat got;
    std::string rows[2];
    return load_in_parts(store, next, got, rows[0], rows[1]) && got.tokens.get_tokens() == memory.tokens &&
        rows[0] == memory.rows(0, 0, memory.size(0)) && rows[1] == memory.rows(1, 0, memory.size(1));
}

static uint64_t bytes_in(const fs::path & dir, const std::string & ext = "") {
    uint64_t res = 0;
    for (const auto & file : fs::recursive_directory_iterator(dir)) {
        if (file.is_regular_file() && file.path().filename() != ".lock" && (ext.empty() || file.path().extension() == ext)) {
            res += file.file_size();
        }
    }
    return res;
}

static server_chat_store_config make_config_append(const fs::path & dir, uint64_t limit = 0) {
    auto res = make_config(dir, limit);
    res.append = true;
    return res;
}

static void test_sum(testing & t) {
    std::string text;
    for (int i = 0; i < 1000; i++) {
        text += (char) (i*7);
    }
    server_chat_sum all;
    all.add(text.data(), text.size());
    for (const size_t step : { 1, 3, 31, 32, 33, 64, 500 }) {
        server_chat_sum sum;
        for (size_t i = 0; i < text.size(); i += step) {
            sum.add(text.data() + i, std::min(step, text.size() - i));
        }
        t.assert_true("in pieces of " + std::to_string(step), sum.get() == all.get());
    }
    for (const size_t i : { 0, 500, 999 }) {
        auto other = text;
        other[i] ^= 1;
        server_chat_sum sum;
        sum.add(other.data(), other.size());
        t.assert_true("one bit", sum.get() != all.get());
    }
    server_chat_sum shorter;
    shorter.add(text.data(), text.size() - 1);
    t.assert_true("cut", shorter.get() != all.get());
    server_chat_sum empty;
    const std::string zeros(32, '\0');
    server_chat_sum zero;
    zero.add(zeros.data(), zeros.size());
    t.assert_true("zeros", empty.get() != zero.get());
}

static void test_append(testing & t) {
    const fs::path dir = new_dir("append");

    test_memory memory(make_tokens(1000, 3000));
    server_chat_store store;
    store.open(make_config_append(dir));
    t.assert_true("first store", save_in_parts(store, make_chat(memory.tokens, 2900, "a", { 90, 2896 }), memory) == SERVER_CHAT_SAVED);
    t.assert_true("the same again", save_in_parts(store, make_chat(memory.tokens, 2900, "a", { 90, 2896 }), memory) == SERVER_CHAT_KNOWN);
    t.assert_equal("one chat file", 1, count_files(dir, ".chat"));
    t.assert_equal("one file with rows", 1, count_files(dir, ".rows"));
    t.assert_equal("no draft file", 0, count_files(dir, ".draft"));
    t.assert_true("loads", loads_as(store, memory));

    // the reply stays as it was
    const uint64_t before = bytes_in(dir, ".rows");
    memory.go_on(3000, make_tokens(20000, 100), 2);
    t.assert_true("second store", save_in_parts(store, make_chat(memory.tokens, 3050, "a", { 90, 3046 }), memory) == SERVER_CHAT_SAVED);
    t.assert_equal("one chat file", 1, count_files(dir, ".chat"));
    t.assert_equal("two files with rows", 2, count_files(dir, ".rows"));
    t.assert_true("only the new rows", bytes_in(dir, ".rows") - before < before/20);
    t.assert_true("loads", loads_as(store, memory));

    // the app leaves the thinking out: the engine goes back to the newest saved state
    memory.go_on(3046, make_tokens(30000, 200), 3);
    t.assert_true("third store", save_in_parts(store, make_chat(memory.tokens, 3200, "a", { 90, 3196 }), memory) == SERVER_CHAT_SAVED);
    t.assert_equal("three files with rows", 3, count_files(dir, ".rows"));

    for (server_chat_store * cur : { &store, new server_chat_store() }) {
        if (cur != &store) {
            cur->open(make_config_append(dir)); // after a restart
        }
        t.assert_true("loads", loads_as(*cur, memory));
        const json info = cur->info();
        t.assert_equal("one chat", (size_t) 1, info.at("chats").size());
        t.assert_true("its whole size", info.at("chats").at(0).at("bytes").get<uint64_t>() == bytes_in(dir));
        t.assert_true("all of it counts", info.at("used_bytes").get<uint64_t>() == bytes_in(dir));
    }

    const std::string key = store.info().at("chats").at(0).at("key").get<std::string>();
    t.assert_equal("deleted", 1, store.erase(key, ""));
    t.assert_equal("no file is left", (uint64_t) 0, bytes_in(dir));
    t.assert_equal("nothing counts", (uint64_t) 0, store.info().at("used_bytes").get<uint64_t>());
    t.assert_equal("nothing half written", 0, count_files(dir, ".tmp"));
}

static void test_append_whole(testing & t) {
    const fs::path dir = new_dir("append whole");
    const auto tokens = make_tokens(1000, 3000);

    server_chat_store store;
    store.open(make_config_append(dir));

    test_memory memory(tokens);
    save_in_parts(store, make_chat(tokens, 2900, "a", { 90, 2896 }), memory);

    const auto n_same = [&](const test_memory & cur, const server_chat & chat) {
        return make_parts_write(store, chat, cur).base.mark.n_tokens;
    };

    auto next = memory;
    next.go_on(3000, make_tokens(20000, 100), 2);
    t.assert_equal("goes on", 3000, n_same(next, make_chat(next.tokens, 3050, "a")));

    auto edited = memory;
    edited.go_on(2000, make_tokens(20000, 1500), 2);
    t.assert_equal("an earlier message was changed: only the first state is left, and most rows would be of no use", 0, n_same(edited, make_chat(edited.tokens, 3400, "a")));

    auto again = test_memory(next.tokens, 5);
    t.assert_equal("the place has read the chat again", 0, n_same(again, make_chat(next.tokens, 3050, "a")));

    auto other = make_chat(next.tokens, 3050, "b");
    t.assert_equal("another chat with the same start", 0, n_same(next, other));

    auto gap = make_chat(next.tokens, 3050, "a");
    gap.tokens.hole.lo0 = 100;
    gap.tokens.hole.lo  = 220;
    t.assert_equal("a chat with a gap", 0, n_same(next, gap));

    // the whole write replaces the old files
    t.assert_true("save", save_in_parts(store, make_chat(again.tokens, 3050, "a", { 3046 }), again) == SERVER_CHAT_SAVED);
    t.assert_equal("one file with rows", 1, count_files(dir, ".rows"));
    t.assert_true("loads", loads_as(store, again));

    // every turn adds a file, until it is better to start over
    size_t n_max = 0;
    for (int i = 0; i < 40; i++) {
        again.go_on(again.size(0), make_tokens(40000 + 100*i, 20), 10 + i);
        t.assert_true("save", save_in_parts(store, make_chat(again.tokens, again.size(0) - 5, "a"), again) == SERVER_CHAT_SAVED);
        n_max = std::max(n_max, (size_t) count_files(dir, ".rows"));
    }
    t.assert_equal("the most files", SERVER_CHAT_STORE_MAX_PARTS, n_max);
    t.assert_true("loads", loads_as(store, again));
}

static void test_append_damaged(testing & t) {
    const fs::path dir = new_dir("append damaged");

    test_memory memory(make_tokens(1000, 3000));
    {
        server_chat_store store;
        store.open(make_config_append(dir));
        save_in_parts(store, make_chat(memory.tokens, 2900, "a", { 90, 2896 }), memory);
        memory.go_on(3000, make_tokens(20000, 100), 2);
        save_in_parts(store, make_chat(memory.tokens, 3050, "a", { 90, 3046 }), memory);
        t.assert_true("loads", loads_as(store, memory));
    }

    std::vector<fs::path> files;
    for (const auto & file : fs::recursive_directory_iterator(dir)) {
        if (file.path().extension() == ".rows" || file.path().extension() == ".chat") {
            files.push_back(file.path());
        }
    }
    t.assert_equal("files", (size_t) 3, files.size());

    for (const auto & path : files) {
        const uint64_t size = fs::file_size(path);
        const std::string all = read_file(path.string(), size);

        const auto check = [&](const std::string & what, const std::string & data) {
            std::ofstream(path, std::ios::binary) << data;
            server_chat_store store;
            store.open(make_config_append(dir));
            t.assert_true(path.extension().string() + ": " + what, !loads_as(store, memory));
        };
        for (const uint64_t pos : { (uint64_t) 0, size/3, size - 33, size - 1 }) {
            auto data = all;
            data[pos] ^= 1;
            check("one bit at " + std::to_string(pos), data);
        }
        check("cut", all.substr(0, size/2));
        check("empty", "");
        check("zeros", std::string(size, '\0'));

        std::ofstream(path, std::ios::binary) << all;
        server_chat_store store;
        store.open(make_config_append(dir));
        t.assert_true("as it was", loads_as(store, memory));
    }

    // the two files with rows under each other's name
    std::vector<fs::path> rows;
    for (const auto & path : files) {
        if (path.extension() == ".rows") {
            rows.push_back(path);
        }
    }
    fs::rename(rows[0], dir / "x");
    fs::rename(rows[1], rows[0]);
    fs::rename(dir / "x", rows[1]);
    server_chat_store store;
    store.open(make_config_append(dir));
    t.assert_true("mixed up", !loads_as(store, memory));
}

static void test_append_crash(testing & t) {
    const fs::path dir = new_dir("append crash");
    const fs::path sub = dir / make_config(dir).setup;

    test_memory first(make_tokens(1000, 3000));
    test_memory memory = first;
    const auto find_chat = [&]() {
        for (const auto & file : fs::directory_iterator(sub)) {
            if (file.path().extension() == ".chat") {
                return file.path();
            }
        }
        return fs::path();
    };

    fs::path path_first;
    {
        server_chat_store store;
        store.open(make_config_append(dir));
        save_in_parts(store, make_chat(memory.tokens, 2900, "a", { 90, 2896 }), memory);
        path_first = find_chat();
        fs::copy_file(path_first, dir / "first");

        memory.go_on(3000, make_tokens(20000, 100), 2);
        save_in_parts(store, make_chat(memory.tokens, 3050, "a", { 90, 3046 }), memory);
    }

    // the power goes away before the last rename: the new rows are there, the new chat file is not
    fs::remove(find_chat());
    fs::copy_file(dir / "first", path_first);
    write_file((sub / "0011223344556677.rows.tmp").string(), 10, 'x');
    write_file((sub / "0011223344556677.rows").string(), 10, 'x');
    {
        // rows that nobody names are not removed while a chat file cannot be read: it could need them
        write_file((sub / "8811223344556677.chat").string(), 100, 'x');
        server_chat_store store;
        store.open(make_config_append(dir));
        t.assert_equal("they stay", 3, count_files(dir, ".rows"));
        t.assert_true("they count", store.info().at("used_bytes").get<uint64_t>() == bytes_in(sub));
        fs::remove(sub / "8811223344556677.chat");
    }
    {
        server_chat_store store;
        store.open(make_config_append(dir));
        t.assert_true("the chat before it", loads_as(store, first));
        t.assert_equal("the lost rows are gone", 1, count_files(dir, ".rows"));
        t.assert_equal("nothing half written", 0, count_files(dir, ".tmp"));

        // the next store goes on from it
        t.assert_true("save", save_in_parts(store, make_chat(memory.tokens, 3050, "a", { 90, 3046 }), memory) == SERVER_CHAT_SAVED);
        t.assert_equal("two files with rows", 2, count_files(dir, ".rows"));
        t.assert_true("loads", loads_as(store, memory));
    }

    // cut after the last rename, before the old chat file was deleted: both name the first rows
    fs::copy_file(dir / "first", path_first);
    server_chat_store store;
    store.open(make_config_append(dir));
    t.assert_equal("both are there", (size_t) 2, store.info().at("chats").size());
    t.assert_true("a file counts once", store.info().at("used_bytes").get<uint64_t>() == bytes_in(sub));
    t.assert_true("loads", loads_as(store, memory));
    const std::string key_first = make_config(dir).setup + "-" + path_first.stem().string();
    t.assert_equal("the old one is deleted", 1, store.erase(key_first, ""));
    t.assert_equal("its rows are still needed", 2, count_files(dir, ".rows"));
    t.assert_true("loads", loads_as(store, memory));
}

// while it lives the folder cannot be listed, as on a drive that has an error. false: this PC lists it all the same
struct test_no_listing {
    fs::path path;
    bool     works;
#if defined(_WIN32)
    HANDLE handle;

    explicit test_no_listing(const fs::path & path) : path(path) {
        handle = CreateFileW(path.c_str(), GENERIC_READ, 0, nullptr, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, nullptr);
        works  = fails();
    }
    ~test_no_listing() { CloseHandle(handle); }
#else
    explicit test_no_listing(const fs::path & path) : path(path) {
        fs::permissions(path, fs::perms::none);
        works = fails();
    }
    ~test_no_listing() { fs::permissions(path, fs::perms::owner_all); }
#endif

    bool fails() const {
        std::error_code ec;
        fs::directory_iterator it(path, ec);
        return (bool) ec;
    }
};

// the drive does not give the whole list at the start: rows that no listed chat names can belong to one that is not listed
static void test_append_half_list(testing & t) {
    const fs::path dir   = new_dir("append half list");
    const fs::path other = dir / server_chat_store_setup(16, 16, false, 0, 2, ID_B);

    test_memory memory(make_tokens(1000, 3000));
    {
        server_chat_store store;
        store.open(make_config_append(dir));
        save_in_parts(store, make_chat(memory.tokens, 2900, "a"), memory);
    }
    fs::create_directories(other);
    write_file((dir / make_config(dir).setup / "0011223344556677.rows").string(), 10, 'x');
    {
        test_no_listing no_listing(other);
        if (!no_listing.works) {
            t.skip("this PC lists the folder all the same");
            return;
        }
        server_chat_store store;
        t.assert_true("open", store.open(make_config_append(dir)));
        t.assert_equal("nothing is removed", 2, count_files(dir / make_config(dir).setup, ".rows"));
        t.assert_true("the chat is there", loads_as(store, memory));
    }
    server_chat_store store;
    store.open(make_config_append(dir));
    t.assert_equal("the next start removes it", 1, count_files(dir, ".rows"));
    t.assert_true("the chat is there", loads_as(store, memory));
}

// a chat file that cannot be read does not name its rows: when it is deleted they go too, those of the others stay
static void test_append_delete_damaged(testing & t) {
    const fs::path dir = new_dir("append delete damaged");

    test_memory a(make_tokens(1000, 1000));
    test_memory b(make_tokens(50000, 1000));
    server_chat_store store;
    store.open(make_config_append(dir));
    save_in_parts(store, make_chat(a.tokens, 900, "a"), a);
    const std::string key_a = store.info().at("chats").at(0).at("key").get<std::string>();
    save_in_parts(store, make_chat(b.tokens, 900, "b"), b);

    const auto path_of = [&](const std::string & key) {
        const std::string setup = make_config(dir).setup;
        return dir / setup / (key.substr(setup.size() + 1) + ".chat");
    };
    fs::resize_file(path_of(key_a), 700);
    write_file(path_of(make_config(dir).setup + "-0011223344556677").string(), 100, 'x');

    t.assert_equal("deleted", 1, store.erase(key_a, ""));
    t.assert_equal("another file that cannot be read could need them", 2, count_files(dir, ".rows"));
    t.assert_equal("deleted", 1, store.erase(make_config(dir).setup + "-0011223344556677", ""));
    t.assert_equal("only the rows of the other chat", 1, count_files(dir, ".rows"));
    t.assert_true("it loads", loads_as(store, b));
    t.assert_equal("all of it counts", bytes_in(dir), store.info().at("used_bytes").get<uint64_t>());
}

static void test_append_limit(testing & t) {
    const fs::path dir = new_dir("append limit");

    test_memory memory(make_tokens(1000, 1000));
    server_chat_store store;
    store.open(make_config_append(dir));
    save_in_parts(store, make_chat(memory.tokens, 900, "a"), memory);
    const uint64_t size = bytes_in(dir);

    // room for a quarter of it more: enough for what is new, not for a second whole chat
    store.open(make_config_append(dir, size + size/4));
    memory.go_on(1000, make_tokens(20000, 50), 2);
    t.assert_true("fits", save_in_parts(store, make_chat(memory.tokens, 1040, "a"), memory) == SERVER_CHAT_SAVED);
    t.assert_true("not full", !store.full());

    memory.go_on(1050, make_tokens(30000, 400), 3);
    t.assert_true("does not fit", save_in_parts(store, make_chat(memory.tokens, 1400, "a"), memory) == SERVER_CHAT_FULL);
    t.assert_true("full", store.full());
    t.assert_equal("nothing is deleted", (size_t) 1, store.info().at("chats").size());
    t.assert_equal("nothing is left of it", 2, count_files(dir, ".rows"));
    t.assert_equal("nothing half written", 0, count_files(dir, ".tmp"));
    t.assert_equal("counted", 1, store.info().at("not_stored").get<int>());

    // the drive refuses the write
    store.open(make_config_append(dir));
    for (const bool fail_rows : { true, false }) {
        const auto chat = make_chat(memory.tokens, 1400, "a");
        auto parts = make_parts_write(store, chat, memory);
        (fail_rows ? parts.rows : parts.rest) = [](const server_chat_write_t & write) { write("x", 1); return false; };
        t.assert_true("failed", store.save(chat, 0, nullptr, false, &parts) == SERVER_CHAT_FAILED);
        t.assert_true("counts as full", store.full());
        t.assert_equal("nothing is left of it", 2, count_files(dir, ".rows"));
        t.assert_equal("nothing half written", 0, count_files(dir, ".tmp"));
    }

    // the stored chat is deleted between the question and the write
    const auto chat = make_chat(memory.tokens, 1400, "a");
    const auto parts = make_parts_write(store, chat, memory);
    t.assert_true("goes on from it", !parts.base.key.empty());
    store.erase("", "a");
    t.assert_true("not without its base", store.save(chat, 0, nullptr, false, &parts) == SERVER_CHAT_CHANGED);
    t.assert_true("as a whole", save_in_parts(store, chat, memory) == SERVER_CHAT_SAVED);
    t.assert_true("loads", loads_as(store, memory));
}

// the switch is turned on and off again over the same folder
static void test_append_switch(testing & t) {
    const fs::path dir = new_dir("append switch");
    const auto setup = make_config(dir).setup;

    // 1. off: exactly the two files of the form before this switch, byte for byte
    const auto tokens = make_tokens(1000, 300);
    const auto chat   = make_chat(tokens, 200, "a", { 90, 196 });
    {
        server_chat_store store;
        store.open(make_config(dir));
        store.save(chat, 5000, writer(5000), false);
        const std::string name = store.info().at("chats").at(0).at("key").get<std::string>().substr(setup.size() + 1);
        const std::set<std::string> expected = { ".lock", setup, setup + "/" + name + ".chat", setup + "/" + name + ".draft" };
        t.assert_true("the files of the form before this switch", listing(dir) == expected);

        std::string data(5000, 'm');
        std::string states;
        for (const int n : { 90, 196 }) {
            data   += std::string(1000 + n, 1) + std::string(500, 2) + "\4\5";
            states += std::string(states.empty() ? "" : ",") + "{\"n_tokens\":" + std::to_string(n) + ",\"pos_min\":0,\"pos_max\":" + std::to_string(n - 1) +
                ",\"size_tgt\":" + std::to_string(1000 + n) + ",\"size_dft\":500,\"size_spec\":2}";
        }
        data += "\7\10\11";
        const auto packed = chat.tokens.serialize();
        data.append(packed.data(), packed.size());
        const std::string info = "{\"conv_id\":\"a\",\"n_tokens\":300,\"n_head\":200,\"n_system\":-1,\"last_user_pos\":-1,\"stored\":" +
            std::to_string(store.info().at("chats").at(0).at("stored").get<int64_t>()) + ",\"states\":[" + states + "]}";
        data += info;

        // the two check sums: of everything before them in this file, and of the file with the guesses
        server_chat_sum sum_chat;
        server_chat_sum sum_draft;
        const std::string draft(100, 'd');
        sum_chat.add(data.data(), data.size());
        sum_draft.add(draft.data(), draft.size());
        const uint64_t sums[2] = { sum_chat.get(), sum_draft.get() };
        data.append((const char *) sums, sizeof(sums));

        const uint64_t sizes[6] = { 5000, 1090 + 1196 + 2*502, 3, packed.size(), info.size(), 100 };
        const uint32_t version[2] = { 4, 0x54414843 };
        data.append((const char *) sizes, sizeof(sizes));
        data.append((const char *) version, sizeof(version));

        const fs::path path = dir / setup / (name + ".chat");
        t.assert_true("the bytes of the form before this switch", fs::file_size(path) == data.size() && read_file(path.string(), data.size()) == data);
    }

    // 2. on: a file of the form before this switch still loads, the next store has the new form
    test_memory memory(tokens);
    memory.go_on(300, make_tokens(20000, 40), 2);
    {
        server_chat_store store;
        store.open(make_config_append(dir));
        const std::string key = store.find(server_tokens(memory.tokens, false), 0, 4096, false);
        t.assert_true("found", !key.empty());
        server_chat got;
        server_chat_parts_read none;
        t.assert_true("loads", store.load(key, [&](const std::string & path_chat, const std::string & path_draft) {
            return read_file(path_chat, 5000) == std::string(5000, 'm') && read_file(path_draft, 100) == std::string(100, 'd');
        }, got, &none));
        t.assert_true("tokens", got.tokens.get_tokens() == tokens);

        t.assert_true("save", save_in_parts(store, make_chat(memory.tokens, 330, "a"), memory) == SERVER_CHAT_SAVED);
        t.assert_equal("one chat file", 1, count_files(dir, ".chat"));
        t.assert_equal("the draft file is gone", 0, count_files(dir, ".draft"));
        t.assert_true("loads", loads_as(store, memory));
    }

    // 3. off: only the next store has the old form again
    server_chat_store store;
    store.open(make_config(dir));
    t.assert_true("loads", loads_as(store, memory));
    t.assert_equal("in the list", (size_t) 1, store.info().at("chats").size());
    t.assert_equal("the file with rows stays", 1, count_files(dir, ".rows"));
    t.assert_equal("no base", (size_t) 0, store.find_bases(server_tokens(memory.tokens, false), "a").size());

    // 4. on again
    server_chat_store again;
    again.open(make_config_append(dir));
    t.assert_true("loads", loads_as(again, memory));
}

// files with rows of a run with the switch on, now it is off: they count, they are deleted with their chat, and what a crash
// left of them is removed at the start
static void test_append_then_off(testing & t) {
    const fs::path dir = new_dir("append then off");
    const fs::path sub = dir / make_config(dir).setup;

    test_memory a(make_tokens(1000, 1000));
    test_memory b(make_tokens(50000, 1000));
    {
        server_chat_store store;
        store.open(make_config_append(dir));
        save_in_parts(store, make_chat(a.tokens, 900, "a"), a);
        a.go_on(1000, make_tokens(20000, 100), 2);
        save_in_parts(store, make_chat(a.tokens, 1050, "a"), a);
        save_in_parts(store, make_chat(b.tokens, 900, "b"), b);
    }
    t.assert_equal("three files with rows", 3, count_files(dir, ".rows"));
    write_file((sub / "0011223344556677.rows").string(), 5000, 'x');
    write_file((sub / "0011223344556677.rows.tmp").string(), 5000, 'x');

    server_chat_store store;
    store.open(make_config(dir));
    t.assert_equal("the rests of a crash are gone", 3, count_files(dir, ".rows") + count_files(dir, ".tmp"));
    t.assert_equal("all of it counts", bytes_in(dir), store.info().at("used_bytes").get<uint64_t>());
    t.assert_true("loads", loads_as(store, a) && loads_as(store, b));

    // the limit knows them
    const uint64_t used = bytes_in(dir);
    store.open(make_config(dir, used + 1000));
    t.assert_true("no room", store.save(make_chat(make_tokens(90000, 300), 200, "c"), 5000, writer(5000), false) == SERVER_CHAT_FULL);

    // chat a goes on, it is written as a whole and its old files are gone
    store.open(make_config(dir));
    a.go_on(1100, make_tokens(30000, 100), 3);
    t.assert_true("stored", store.save(make_chat(a.tokens, 1150, "a"), 5000, writer(5000), false) == SERVER_CHAT_SAVED);
    t.assert_equal("only the rows of chat b", 1, count_files(dir, ".rows"));

    t.assert_equal("deleted", 1, store.erase("", "b"));
    t.assert_equal("with its rows", 0, count_files(dir, ".rows"));
    t.assert_equal("chat a counts", bytes_in(dir), store.info().at("used_bytes").get<uint64_t>());
}

//
// a write on a thread of its own (AIDEV_CHAT_STORE_ASYNC)
//

static void test_copy_fits(testing & t) {
    t.assert_true("fits", server_chat_copy_fits(900*MB, 16*GB));
    t.assert_true("the most", server_chat_copy_fits(SERVER_CHAT_STORE_COPY_MAX, 4*SERVER_CHAT_STORE_COPY_MAX));
    t.assert_true("too large", !server_chat_copy_fits(SERVER_CHAT_STORE_COPY_MAX + 1, 1000*GB));
    t.assert_true("not enough free RAM", !server_chat_copy_fits(900*MB, 3*GB));
}

static void test_job(testing & t) {
    const fs::path dir = new_dir("job");

    server_chat_store store;
    auto config = make_config(dir);
    config.async = true;
    store.open(config);

    t.assert_true("nothing is written", !store.is_writing() && !store.job_ended(true));

    const auto tokens = make_tokens(1000, 300);
    auto chat = std::make_shared<const server_chat>(make_chat(tokens, 200, "a", { 196 }));

    std::atomic<bool> go = false;
    const auto slow = [&](const server_chat_files_t & write) -> server_chat_files_t {
        return [&go, write](const std::string & path_chat, const std::string & path_draft) {
            while (!go) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            return write(path_chat, path_draft);
        };
    };

    // the chat is not in the list before the write has ended, but a request for it knows that it has to wait
    auto job = store.start_job(chat, [&, write = slow(writer(1000))]() { return store.save(*chat, 1000, write, false); });
    const auto next  = server_tokens(make_tokens(1000, 340), false);
    const auto other = server_tokens(make_tokens(9000, 340), false);
    t.assert_true("is written", store.is_writing() && !job->is_done() && !store.job_ended(false));
    t.assert_equal("not in the list", (size_t) 0, store.info().at("chats").size());
    t.assert_equal("not found", std::string(), store.find(next, 0, 4096, false));
    t.assert_true("its next request waits", store.waits_for_job(next, 4096));
    t.assert_true("another chat does not", !store.waits_for_job(other, 4096));

    go = true;
    t.assert_true("written", job->wait() == SERVER_CHAT_SAVED);
    t.assert_true("nobody waits any more", !store.is_writing() && !store.waits_for_job(next, 4096));
    t.assert_true("said once", store.job_ended(false) && !store.job_ended(false));
    t.assert_equal("the key is known before", job->key, store.find(next, 0, 4096, false));
    job.reset();

    // a request that needs a stored chat waits too, a load and a write do not run side by side
    go = false;
    auto chat_2 = std::make_shared<const server_chat>(make_chat(make_tokens(5000, 300), 200, "b"));
    store.start_job(chat_2, [&, write = slow(writer(1000))]() { return store.save(*chat_2, 1000, write, false); });
    t.assert_true("a stored chat", store.waits_for_job(next, 4096));
    t.assert_true("a new chat", !store.waits_for_job(other, 4096));
    go = true;
    t.assert_true("wait for it", store.job_ended(true));
    t.assert_equal("two chats", (size_t) 2, store.info().at("chats").size());

    // the write fails: as without a thread. the next job says that this one has ended
    auto chat_3 = std::make_shared<const server_chat>(make_chat(make_tokens(7000, 300), 200, "c"));
    auto failed = store.start_job(chat_3, [&]() { return store.save(*chat_3, 1000, [](const std::string &, const std::string &) { return false; }, false); });
    t.assert_true("failed", failed->wait() == SERVER_CHAT_FAILED);
    t.assert_true("counts as full", store.full());
    t.assert_equal("counted", 1, store.info().at("not_stored").get<int>());
    auto thrown = store.start_job(chat_3, []() -> server_chat_save_result { throw std::runtime_error("drive is gone"); });
    t.assert_true("the one before it has ended", store.job_ended(false));
    t.assert_true("a drive that is gone does not end the engine", thrown->wait() == SERVER_CHAT_FAILED);
    t.assert_true("ended", store.job_ended(true));
    t.assert_equal("nothing half written", 0, count_files(dir, ".tmp"));
}

// what a place does with the write of its chat, with a stand-in for the engine: nothing here touches a context
static void test_job_place(testing & t) {
    const fs::path dir = new_dir("job place");

    auto & store = server_chat_store_get();
    auto config = make_config(dir);
    config.async = true;
    store.open(config);

    server_prompt prompt;
    prompt.tokens = server_tokens(make_tokens(1000, 300), false);
    const server_chat_place place = { 0, nullptr, nullptr, nullptr, prompt };

    std::atomic<int> go = 0;
    const auto start = [&](const server_chat_files_t & write) {
        go = 0;
        auto chat = std::make_shared<const server_chat>(make_chat(make_tokens(1000, 300), 200));
        server_chat_store::place info;
        info.is_chat = true;
        info.pending = true;
        info.meta    = chat->meta;
        info.job     = store.start_job(chat, [&, chat, write]() {
            while (go == 0) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            return store.save(*chat, 1000, write, false);
        });
        store.set_place(0, std::move(info));
    };
    const auto refuse = [](const std::string &, const std::string &) { return false; };

    server_task task(SERVER_TASK_TYPE_COMPLETION);
    task.tokens = server_tokens(make_tokens(1000, 340), false);

    start(refuse);
    t.assert_true("the place keeps its chat", !server_chat_store_put(place, false, true) && store.get_place(0).pending);
    t.assert_true("a request for the place waits", server_chat_store_waits(0, 4096, task));
    t.assert_true("a request for its chat waits elsewhere", server_chat_store_waits(1, 4096, task));
    go = 1;
    t.assert_true("a write that failed: the chat stays", !server_chat_store_put(place, false, false));
    t.assert_true("and it is not written again by itself", !store.get_place(0).pending && store.get_place(0).is_chat && !store.get_place(0).job);
    t.assert_true("nobody waits any more", !server_chat_store_waits(0, 4096, task));
    store.job_ended(true);

    // the next message of the chat comes before the write has ended
    start(writer(1000));
    t.assert_true("it goes on", server_chat_store_goes_on(0, prompt.tokens, task));
    t.assert_true("the place does not wait for the thread", !store.get_place(0).pending && !store.get_place(0).job);
    const std::string key = store.get_place(0).key;
    go = 1;
    store.job_ended(true);
    t.assert_equal("the file is there all the same", key, store.find(task.tokens, 0, 4096, false));
    store.erase(key, "");

    start(writer(1000));
    go = 1;
    t.assert_true("on the drive: the place is free", server_chat_store_put(place, false, false));
    t.assert_true("free", !store.get_place(0).is_chat && !store.get_place(0).pending && !store.get_place(0).job);
    store.job_ended(true);

    store.open(make_config(""));
}

// three places: the chat of one is being written, another one is working, and a new chat starts in the third, which is free.
// it must not wait for the drive, the one that works would stand still
static void test_job_free_place(testing & t) {
    const fs::path dir = new_dir("job free place");

    auto & store = server_chat_store_get();
    auto config = make_config(dir);
    config.n_places = 3;
    config.async    = true;
    store.open(config);

    std::atomic<bool> go = false;
    auto chat = std::make_shared<const server_chat>(make_chat(make_tokens(1000, 300), 200));
    server_chat_store::place info;
    info.is_chat = true;
    info.pending = true;
    info.meta    = chat->meta;
    info.job     = store.start_job(chat, [&, chat]() {
        while (!go) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        return store.save(*chat, 1000, writer(1000), false);
    });
    store.set_place(0, std::move(info));

    server_task task(SERVER_TASK_TYPE_COMPLETION);
    task.tokens = server_tokens(make_tokens(9000, 340), false);
    t.assert_true("the request does not need what is written", !server_chat_store_waits(2, 4096, task));

    // what the engine does before it starts a chat in a place. it runs on a thread here, so that the test sees that it waits
    const auto put_ends = [&](server_prompt & prompt, bool retry) {
        std::atomic<bool> done = false;
        bool res = true;
        std::thread thread([&]() {
            res  = server_chat_store_put({ 2, nullptr, nullptr, nullptr, prompt }, retry, false);
            done = true;
        });
        for (int i = 0; i < 3000 && !done; i++) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        const bool in_time = done;
        if (!in_time) {
            go = true; // or it would never end
        }
        thread.join();
        return in_time && !res && store.is_writing();
    };

    server_prompt empty;
    t.assert_true("a free place", put_ends(empty, true));
    t.assert_true("a free place, the first try", put_ends(empty, false));

    // no request of a chat left these tokens there, they are never stored
    server_prompt prompt;
    prompt.tokens = server_tokens(make_tokens(5000, 300), false);
    t.assert_true("a place without a chat", put_ends(prompt, true));

    // too short for the store
    prompt.tokens = server_tokens(make_tokens(5000, SERVER_CHAT_STORE_MIN_TOKENS - 1), false);
    server_chat_store::place short_chat;
    short_chat.is_chat = true;
    store.set_place(2, std::move(short_chat));
    t.assert_true("a place with a short chat", put_ends(prompt, true));

    go = true;
    t.assert_true("the write ends", store.job_ended(true));
    t.assert_equal("the chat is on the drive", 1, count_files(dir, ".chat"));

    store.open(make_config(""));
}

// a copy in RAM that is shorter than the engine said is a write that failed, not a stored chat
static void test_copy_short(testing & t) {
    const fs::path dir = new_dir("copy short");

    // what the engine gives: 4 bytes, the place, the chat memory
    const std::string front(8, 'f');
    const std::string model = front + std::string(1000, 'm');
    const std::string draft = front + std::string(300, 'd');
    const auto make_copy = [](const std::string & a, const std::string & b, uint64_t size) {
        auto res = std::make_shared<server_chat_copy>(size);
        res->add(a.data(), a.size());
        res->size_tgt = a.size();
        res->add(b.data(), b.size());
        return res;
    };
    const uint64_t size = model.size() + draft.size();
    t.assert_true("complete", make_copy(model, draft, size)->is_complete());
    t.assert_true("one byte is missing", !make_copy(model, draft, size + 1)->is_complete());
    t.assert_true("more than there is room for", !make_copy(model, draft, size - 1)->is_complete());

    server_chat_store store;
    auto config = make_config(dir);
    config.async = true;
    store.open(config);

    const auto chat = std::make_shared<const server_chat>(make_chat(make_tokens(1000, 300), 200, "a"));
    const auto save = [&](std::shared_ptr<server_chat_copy> copy) {
        auto job = store.start_job(chat, [&store, chat, copy]() {
            return store.save(*chat, 1300 + 2*12, [copy](const std::string & path_chat, const std::string & path_draft) {
                return server_chat_copy_save(*copy, path_chat, path_draft);
            }, false);
        });
        return job->wait();
    };
    const auto left = [&]() { return count_files(dir, ".chat") + count_files(dir, ".draft") + count_files(dir, ".rows") + count_files(dir, ".tmp"); };

    t.assert_true("short: failed", save(make_copy(model, draft, size + 1)) == SERVER_CHAT_FAILED);
    t.assert_equal("nothing is left of it", 0, left());
    t.assert_true("counts as full", store.full());
    t.assert_equal("counted", 1, store.info().at("not_stored").get<int>());

    t.assert_true("complete: stored", save(make_copy(model, draft, size)) == SERVER_CHAT_SAVED);
    t.assert_true("not full", !store.full());
    std::string start(12, '\0');
    const uint32_t numbers[3] = { LLAMA_STATE_SEQ_MAGIC, LLAMA_STATE_SEQ_VERSION, 0 };
    memcpy(&start[0], numbers, sizeof(numbers));
    server_chat got;
    t.assert_true("loads", store.load(store.info().at("chats").at(0).at("key").get<std::string>(), [&](const std::string & path_chat, const std::string & path_draft) {
        return read_file(path_chat, 1012) == start + std::string(1000, 'm') && fs::file_size(path_draft) == 312 && read_file(path_draft, 312) == start + std::string(300, 'd');
    }, got));
    store.erase("", "a");

    // the same with files for the rows
    store.open(make_config_append(dir));
    test_memory memory(make_tokens(1000, 300));
    for (const uint64_t n_missing : { 1, 0 }) {
        auto parts = make_parts_write(store, *chat, memory);
        std::string rows;
        parts.rows([&](const void * data, size_t n) { rows.append((const char *) data, n); return true; });
        server_chat_copy_to_parts(make_copy(rows, REST, parts.size + n_missing), parts);
        t.assert_true("rows", store.save(*chat, 0, nullptr, false, &parts) == (n_missing ? SERVER_CHAT_FAILED : SERVER_CHAT_SAVED));
        t.assert_equal("files", n_missing ? 0 : 2, left());
        t.assert_true("counts as full", store.full() == (n_missing > 0));
    }
    t.assert_true("loads", loads_as(store, memory));
}

// a chat waits until the thread has written another one, and its next request comes to a third place: it waits for its chat
static void test_job_next(testing & t) {
    const fs::path dir = new_dir("job next");

    auto & store = server_chat_store_get();
    auto config = make_config(dir);
    config.n_places = 3;
    config.async    = true;
    store.open(config);

    std::atomic<bool> go = false;
    auto chat = std::make_shared<const server_chat>(make_chat(make_tokens(1000, 300), 200));
    auto job  = store.start_job(chat, [&, chat]() {
        while (!go) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        return store.save(*chat, 1000, writer(1000), false);
    });

    server_prompt prompt;
    prompt.tokens = server_tokens(make_tokens(5000, 300), false);
    prompt.checkpoints.push_back(make_state(196));

    const auto set = [&](bool pending) {
        server_chat_store::place info;
        info.is_chat = true;
        info.pending = pending;
        store.set_place(1, std::move(info));
    };
    set(true);
    t.assert_true("the chat has to wait for its turn", !server_chat_store_put({ 1, nullptr, nullptr, nullptr, prompt }, false, true) && store.get_place(1).pending);

    server_task task(SERVER_TASK_TYPE_COMPLETION);
    task.tokens = server_tokens(make_tokens(5000, 340), false);
    t.assert_true("nothing else says so", !server_chat_store_waits(2, 4096, task));
    t.assert_true("its next request", server_chat_store_waits_for(1, prompt, task));

    // the thinking of the reply is left out: it goes on from the saved state
    auto edited = make_tokens(5000, 220);
    edited.insert(edited.end(), 100, 7);
    task.tokens = server_tokens(edited, false);
    t.assert_true("from a saved state", server_chat_store_waits_for(1, prompt, task));

    auto start = make_tokens(5000, 100);
    start.insert(start.end(), 100, 7);
    task.tokens = server_tokens(start, false);
    t.assert_true("only the same start", !server_chat_store_waits_for(1, prompt, task));

    task.tokens = server_tokens(make_tokens(9000, 340), false);
    t.assert_true("another chat", !server_chat_store_waits_for(1, prompt, task));

    task.tokens = server_tokens(make_tokens(5000, 340), false);
    set(false);
    t.assert_true("a chat that found no room is not waited for", !server_chat_store_waits_for(1, prompt, task));
    set(true);
    task.params.cache_prompt = false;
    t.assert_true("a request that does not want what was read", !server_chat_store_waits_for(1, prompt, task));

    go = true;
    store.job_ended(true);
    store.open(make_config(""));
}

// a drive that is slow to list or rename: the engine still gets to know its places, it asks for them before every step
static void test_job_slow_drive(testing & t) {
    const fs::path dir = new_dir("job slow drive");

    server_chat_store store;
    auto config = make_config(dir);
    config.async = true;
    store.open(config);

    // asked while the store holds its list, as it does during a listing and a rename
    std::atomic<bool> go = false;
    std::atomic<bool> is_there = false;
    store.drive_free = [&]() {
        is_there = true;
        while (!go) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        return 100*GB;
    };
    auto chat = std::make_shared<const server_chat>(make_chat(make_tokens(1000, 300), 200));
    store.start_job(chat, [&, chat]() { return store.save(*chat, 1000, writer(1000), false); });
    while (!is_there) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }

    std::atomic<bool> done = false;
    std::thread thread([&]() {
        server_chat_store::place info;
        info.is_chat = true;
        store.set_place(1, std::move(info));
        store.note_conv_id("cmpl-1", "conv-1");
        done = store.get_place(1).is_chat && store.get_conv_id("cmpl-1", true) == "conv-1";
    });
    for (int i = 0; i < 3000 && !done; i++) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    t.assert_true("the places can be asked for", done && !go);
    go = true;
    thread.join();
    t.assert_true("the write ends", store.job_ended(true));
}

// the switch decides alone whether a chat is copied and written by a thread, whatever the caller says about the other places
static void test_job_switch(testing & t) {
    const fs::path dir = new_dir("job switch");
    auto & store = server_chat_store_get();

    for (const bool async : { false, true }) {
        const std::string name = async ? "on: " : "off: ";

        auto config = make_config(dir);
        config.async = async;
        store.open(config);
        t.assert_true(name + "another place is working", store.writes_aside(true) == async);
        t.assert_true(name + "no other place is working", !store.writes_aside(false));

        // there is no engine here, so every copy ends after it has asked for the free RAM
        int n_copies = 0;
        store.ram_free = [&]() { n_copies++; return 100*GB; };

        server_prompt prompt;
        prompt.tokens = server_tokens(make_tokens(1000, 300), false);
        for (const bool busy : { true, false }) {
            server_chat_store::place info;
            info.is_chat = true;
            info.pending = true;
            store.set_place(0, std::move(info));
            t.assert_true(name + "not stored", !server_chat_store_put({ 0, nullptr, nullptr, nullptr, prompt }, false, busy));
            t.assert_true(name + "asked once", !store.get_place(0).pending && !store.get_place(0).job);
            t.assert_true(name + "no thread", !store.is_writing() && !store.job_ended(true));
        }
        t.assert_equal(name + "copies", async ? 1 : 0, n_copies);

        std::atomic<bool> has_run = false;
        auto chat = std::make_shared<const server_chat>(make_chat(prompt.tokens.get_tokens(), 200));
        auto job  = store.start_job(chat, [&]() { has_run = true; return SERVER_CHAT_SAVED; });
        t.assert_true(name + "a thread", (job != nullptr) == async && store.job_ended(true) == async && has_run == async);
    }

    store.open(make_config(""));
}

int main(int argc, char ** argv) {
    g_root = argc > 1 ? fs::path(argv[1]) : fs::temp_directory_path() / "test-server-chat-store";
    g_root = fs::absolute(g_root).make_preferred();
    fs::create_directories(g_root);

    testing t(std::cout);

    t.test("setup name", test_setup_name);
    t.test("fits", test_fits);
    t.test("same chat", test_same_chat);
    t.test("usable", test_usable);
    t.test("pick states", test_pick_states);
    t.test("off", test_off);
    t.test("round trip", test_round_trip);
    t.test("gap", test_gap);
    t.test("worth it", test_worth_it);
    t.test("replace", test_replace);
    t.test("full", test_full);
    t.test("real size", test_real_size);
    t.test("failed writes", test_failed);
    t.test("refused load", test_refused_load);
    t.test("damaged files", test_damaged);
    t.test("other setup", test_other_setup);
    t.test("rests of a crash", test_crash_rests);
    t.test("other names", test_other_names);
    t.test("drive away", test_drive_away);
    t.test("order", test_order);
    t.test("places", test_places);
    t.test("api", test_api);
    t.test("reply header", test_reply_header);
    t.test("slot save path", test_slot_save_path);
    t.test("check sum", test_sum);
    t.test("append", test_append);
    t.test("append: as a whole", test_append_whole);
    t.test("append: damaged files", test_append_damaged);
    t.test("append: crash", test_append_crash);
    t.test("append: half a list", test_append_half_list);
    t.test("append: delete a damaged chat", test_append_delete_damaged);
    t.test("append: limit", test_append_limit);
    t.test("append: on and off", test_append_switch);
    t.test("append: on, then off", test_append_then_off);
    t.test("copy fits", test_copy_fits);
    t.test("job", test_job);
    t.test("job of a place", test_job_place);
    t.test("job: a free place", test_job_free_place);
    t.test("job: the next request", test_job_next);
    t.test("job: a slow drive", test_job_slow_drive);
    t.test("job: the switch", test_job_switch);
    t.test("job: a short copy", test_copy_short);

    return t.summary();
}
