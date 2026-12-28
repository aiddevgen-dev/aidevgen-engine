#pragma once

#include "server-common.h"
#include "server-http.h"
#include "server-slot-sched.h"

#include <atomic>
#include <cstdint>
#include <cstring>
#include <deque>
#include <filesystem>
#include <functional>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

struct common_speculative;
struct server_task;

// v1.2.6: finished chats on the drive.
// a chat is written to a folder as soon as its reply has finished, then its place is free and its memory is given back.
// the chat is loaded again when its next request comes. nothing is deleted to make room: a chat that does not fit stays
// in its place.
//
// it is the drive side of server_prompt_cache_disk with two differences that its file format does not allow: a chat goes
// straight from the chat memory into the file (llama_state_seq_save_file), never through a copy in RAM, and it does not
// need the RAM room (--cache-ram). the id of the model and setup is the same one (server_prompt_cache_disk_compat).
//
// off unless AIDEV_CHAT_STORE_DIR names a folder. AIDEV_CHAT_STORE_MAX_MB is its limit, 0 or missing = no limit.
//
// one chat: <folder>/<setup>/<hash>.chat    chat memory | saved states | drafting state | tokens | info | tail
//           <folder>/<setup>/<hash>.draft   chat memory of the drafting part, only when there is one
//
// AIDEV_CHAT_STORE_APPEND=1: a store writes only what is new since the last store of that chat. what the chat memory holds for
// each token ("rows", nearly all of a long chat) goes into files of its own, and those are never changed:
//           <folder>/<setup>/<hash>.chat    chat memory without the rows | saved states | drafting state | tokens | info | check sum | tail
//           <folder>/<setup>/<name>.rows    rows of some of the tokens | tail
// a store of a longer chat adds one .rows file with the new tokens and writes a new .chat file, which names every .rows file
// that it needs. the rename of the .chat file is the last step: a write that is cut before it leaves the last stored chat as it
// was. an engine that does not know this form takes the .chat file for one of another version, it reads the chat again
// the switch only says how a chat is written: without it both forms are still read, counted and deleted
//
// AIDEV_CHAT_STORE_ASYNC=1: while another place is working, a finished chat is copied in RAM and a thread of its own writes the
// copy to the drive, so that the other place does not stand still for that time. the chat stays in its place until it is on the
// drive. a request that needs the place, or a stored chat, meanwhile waits for the end of the write like for a busy place

// a shorter chat is not written: reading it again takes about as long as loading it. a load takes about 0.25 s
// (measured, 2,048 tokens), in which a processor with 12 threads reads about 31 tokens (124 tok/s). estimate: twice that
constexpr int32_t SERVER_CHAT_STORE_MIN_TOKENS = 64;

// a long chat takes longer to load, so it has to save one token more for every so many tokens that it has. the same estimate:
// 65,536 tokens load in 1.5 to 2.3 s (measured), in which that processor reads 190 to 290 tokens, twice that is one of 115 to 170
constexpr int32_t SERVER_CHAT_STORE_LOAD_SHARE = 128;

// what always stays free on the drive (estimate)
constexpr uint64_t SERVER_CHAT_STORE_DRIVE_FREE = 1024ull*1024*1024;

// after this many writes in a row that the drive refused the store is off for this run (estimate)
constexpr int SERVER_CHAT_STORE_MAX_FAILED = 3;

// a chat in more .rows files than this is written as a whole again: a load opens every one of them (estimate)
constexpr size_t SERVER_CHAT_STORE_MAX_PARTS = 32;

// so many tokens before a point have to be the same bytes in the chat memory and on the drive, then so are all before them: the
// chat was not read again from an earlier point. rows below 16 bit hide a small difference, so it is not one token (estimate)
constexpr int32_t SERVER_CHAT_STORE_MARK_TOKENS = 64;

// a chat that needs more RAM than this for its copy is written without one, the other places wait for the drive then (estimate:
// 65,536 tokens at 4 bit are 0.87 GB, calculated). it also has to be at most the part 1/SERVER_CHAT_STORE_COPY_SHARE of the free RAM
constexpr uint64_t SERVER_CHAT_STORE_COPY_MAX   = 1024ull*1024*1024;
constexpr uint64_t SERVER_CHAT_STORE_COPY_SHARE = 4;

// a point of the chat that the engine can go back to, a recurrent state cannot be cut
using server_chat_state = std::shared_ptr<const common_prompt_checkpoint>;

// a copy of the chat memory in RAM, for a write on a thread of its own. it has two pieces: the model and the drafting part, or
// with AIDEV_CHAT_STORE_APPEND the rows and the rest
struct server_chat_copy {
    std::unique_ptr<uint8_t[]> data; // not a vector: that would write every byte twice
    uint64_t size     = 0; // what the engine said that it is, in bytes
    uint64_t used     = 0; // what it gave
    uint64_t size_tgt = 0; // where the second piece starts

    explicit server_chat_copy(uint64_t size) : data(new uint8_t[size]), size(size) {}

    bool add(const void * src, size_t n) {
        if (n > size - used) {
            return false;
        }
        memcpy(data.get() + used, src, n);
        used += n;
        return true;
    }

    // false: the engine gave less than it said. such a copy is not stored, it counts as a write that failed
    bool is_complete() const { return used == size && size_tgt <= used; }
};

// what is known of a chat besides its tokens
struct server_chat_meta {
    std::string conv_id; // X-Conversation-Id of its last request, empty = none

    int32_t n_tokens = 0;
    int32_t n_head   = 0; // tokens up to the end of the last user message: a request that goes on from here has all of them

    std::vector<int32_t> n_states; // tokens of each saved state in the file, in the order of the chat

    int32_t n_system      = -1; // see server_prompt
    int32_t last_user_pos = -1;

    int64_t t_stored = 0; // seconds since 1970
};

// a point where a longer chat can go on from the stored one: its end or a saved state
struct server_chat_mark {
    int32_t  n_tokens = 0;
    int32_t  n_draft  = 0; // tokens that the drafting part has up to there
    uint64_t sum      = 0; // of the last rows before it, see SERVER_CHAT_STORE_MARK_TOKENS
};

// a .rows file as the .chat file names it. [0] is the model, [1] the drafting part
struct server_chat_part {
    std::string name; // file name without its ending

    uint64_t size = 0; // of the file, in bytes
    uint64_t sum  = 0; // of its rows

    // the file has the rows of the tokens [n0, n1), those from n_use on are not of this chat any more
    int32_t n0   [2] = { 0, 0 };
    int32_t n1   [2] = { 0, 0 };
    int32_t n_use[2] = { 0, 0 };
};

// check sum over any number of pieces: a file that was cut, mixed up or that the drive gives back wrong has another one
class server_chat_sum {
public:
    void     add(const void * data, size_t size);
    uint64_t get() const;

private:
    uint64_t s[4] = { 1, 2, 3, 4 };
    uint64_t n    = 0;
    uint8_t  buf[32]; // the last n % 32 bytes
};

// one stored chat
struct server_chat_entry {
    std::string setup; // name of the sub-folder
    std::string name;  // file name without its ending

    server_chat_meta meta;

    uint64_t size = 0; // of all its files, in bytes. without the .rows files
    std::filesystem::file_time_type t_used;

    std::vector<server_chat_part> parts; // its .rows files, empty = the .chat file has the whole chat memory
    std::vector<server_chat_mark> marks;

    server_tokens tokens; // only for the chats of the running setup, the others are never loaded

    bool readable = false; // false: not a complete chat file. it takes room, nothing else is known about it
    bool refused  = false; // could not be loaded in this run, it is not tried again

    // the name that the api shows. the api only compares it, it is never made into a path
    std::string key() const { return setup + "-" + name; }
};

//
// the rules, without files and without a model
//

// name of the sub-folder. a chat file only loads with the precision, the index, the number of guesses and the number of
// places that it was written with, so each setup has a sub-folder of its own and a changed setup does not find the old files
// id: 16 hex characters, everything else that makes a file unusable (the model, adapters, ...)
std::string server_chat_store_setup(int bits_k, int bits_v, bool small_index, int n_guesses, int n_places, const std::string & id);

// true if a file of `size` bytes has room when it replaces files of `size_old` bytes. limit: 0 = none
bool server_chat_store_fits(uint64_t used, uint64_t size_old, uint64_t size, uint64_t limit, uint64_t drive_free);

// true if a chat with `n_tokens` tokens, `n_common` of them the same, is the stored chat some messages later (or its last
// message again), so that it takes the place of the stored one
bool server_chat_is_same(const server_chat_meta & stored, int32_t n_common, int32_t n_tokens, const std::string & conv_id);

// true if it went on from a stored chat that has an id, without giving one: a side job of the app, such as a title
bool server_chat_is_side_job(const server_chat_meta & stored, int32_t n_common, const std::string & conv_id);

// how many tokens a request can skip when it starts from the stored chat
// can_cut: the chat memory can be cut at any token. a recurrent state cannot, it goes on from its end or from a saved state
int32_t server_chat_usable(const server_chat_meta & stored, int32_t n_common, int32_t n_tokens, bool can_cut);

// the saved states that are stored with a chat, each takes about 70 MB:
// - the newest, a few tokens before the end of the last request: the next message goes on from there when the app leaves the
//   thinking of the reply out, and so does the same message again
// - the first, after the system prompt and the tools: a chat that was shortened or changed far back goes on from there
std::list<server_chat_state> server_chat_pick_states(const std::list<server_chat_state> & all);

// true if a chat may be copied in RAM before it is written
bool server_chat_copy_fits(uint64_t size, uint64_t ram_free);

// the .rows files that a chat takes over when it goes on from this point of the stored one. empty: it is better written as a
// whole, because there are too many files or because more than half of their rows are not used any more
std::vector<server_chat_part> server_chat_cut_parts(const std::vector<server_chat_part> & parts, const server_chat_mark & mark);

//
// the store
//

struct server_chat_store_config {
    std::string dir; // empty = no store
    uint64_t    limit = 0; // in bytes, 0 = none
    std::string setup; // see server_chat_store_setup()
    int         n_places = 1;
    bool        has_mtmd = false;
    bool        append   = false; // AIDEV_CHAT_STORE_APPEND
    bool        async    = false; // AIDEV_CHAT_STORE_ASYNC
};

enum server_chat_save_result {
    SERVER_CHAT_SAVED,   // written, the place can be freed
    SERVER_CHAT_KNOWN,   // on the drive already, the place can be freed
    SERVER_CHAT_FULL,    // no room, the chat stays in its place
    SERVER_CHAT_FAILED,  // the drive refused the write, the chat stays in its place
    SERVER_CHAT_SKIPPED, // not a chat for the store, it stays in its place
    SERVER_CHAT_CHANGED, // the stored chat whose rows it wanted to take over is not there any more, the caller writes all of it
};

// writes or reads the chat memory. first the file of the chat, then the one of the drafting part
using server_chat_files_t = std::function<bool(const std::string & path_chat, const std::string & path_draft)>;

using server_chat_write_t = std::function<bool(const void * data, size_t size)>;
using server_chat_read_t  = std::function<bool(void * data, size_t size)>; // data == nullptr: read over them

// a stored chat that this one goes on from
struct server_chat_base {
    std::string      key;
    server_chat_mark mark;
    std::vector<server_chat_part> parts; // what is taken over
};

// how a chat is written when its rows have files of their own
struct server_chat_parts_write {
    server_chat_base base; // key empty = none, all rows are written
    server_chat_part part; // the rows that are written now. empty when nothing is new
    std::vector<server_chat_mark> marks;

    uint64_t size = 0; // what the two write, in bytes

    std::function<bool(const server_chat_write_t &)> rows;
    std::function<bool(const server_chat_write_t &)> rest;
};

// write a copy. false if it is not complete
// what llama_state_seq_get_data() gave for the model and the drafting part, as the files that llama_state_seq_save_file() writes
bool server_chat_copy_save(const server_chat_copy & copy, const std::string & path_chat, const std::string & path_draft);
// the rows and the rest
void server_chat_copy_to_parts(const std::shared_ptr<const server_chat_copy> & copy, server_chat_parts_write & parts);

// reads it back. the rest comes first, then every .rows file
struct server_chat_parts_read {
    std::function<bool(const std::vector<server_chat_part> & parts, const server_chat_read_t &)> rest;
    std::function<bool(const server_chat_part & part, const server_chat_read_t &)> rows;
};

struct server_chat {
    server_chat_meta meta;
    server_tokens    tokens;   // with the gap of a chat that has forgotten tokens
    std::vector<uint8_t> spec; // state of the drafting method

    std::list<server_chat_state> states; // in the order of the chat, see server_chat_pick_states()

    // only when it is read from the drive
    std::vector<server_chat_part> parts;
    std::vector<server_chat_mark> marks;
};

// a chat that a thread of its own writes to the drive
struct server_chat_job {
    ~server_chat_job() { wait(); }

    bool is_done() const { return done; }

    // only for the thread that runs the chats
    server_chat_save_result wait() {
        if (thread.joinable()) {
            thread.join();
        }
        return result;
    }

    std::string key; // of the stored chat, once it is there

    // of the chat, not changed while the thread runs
    server_chat_meta meta;
    std::shared_ptr<const server_chat> chat;

private:
    friend class server_chat_store;

    std::thread       thread;
    std::atomic<bool> done = false;
    server_chat_save_result result = SERVER_CHAT_FAILED;
};

class server_chat_store {
public:
    // makes the folder, removes what a crash left behind and reads the list. false: there is no store
    bool open(const server_chat_store_config & config);

    bool enabled() const { return on; }

    //
    // for the thread that runs the chats
    //

    // size_memory: what `write` is going to write, in bytes
    // retry: another chat needs the place. it is the same chat as before, so it is not counted once more as not stored
    // parts: used in place of `write` and `size_memory` when the rows get files of their own
    server_chat_save_result save(const server_chat & chat, uint64_t size_memory, const server_chat_files_t & write, bool retry, const server_chat_parts_write * parts = nullptr);

    bool append() const { return config.append; }

    //
    // a write on a thread of its own, one at a time
    //

    bool async() const { return config.async; }

    // true if a finished chat is copied in RAM and written by a thread of its own. busy: another place is working
    // every place that makes a copy or a thread asks here: without AIDEV_CHAT_STORE_ASYNC there is neither
    bool writes_aside(bool busy) const { return busy && config.async; }

    // save: calls save() with this chat, it runs on the thread. returns what the place keeps until the chat is on the drive
    // null: there are no threads, see writes_aside()
    std::shared_ptr<server_chat_job> start_job(std::shared_ptr<const server_chat> chat, const std::function<server_chat_save_result()> & save);

    // true while the thread writes a chat
    bool is_writing() const { return job && !job->is_done(); }

    void wait_job() { if (job) { job->wait(); } }

    // true once after every write. wait: also for one that has not ended
    bool job_ended(bool wait);

    // true if this request has to wait for the end of the write: its chat is the one that is written, or one that is loaded
    // from the drive. n_ctx: the chat memory of its place
    bool waits_for_job(const server_tokens & tokens, int32_t n_ctx);

    // the points of stored chats that this one can go on from, the longest first. the caller compares their sums
    std::vector<server_chat_base> find_bases(const server_tokens & tokens, const std::string & conv_id);

    // the stored chat that saves the most reading, empty if none is worth a load
    // n_have: tokens that the request can skip without the store. n_ctx: the chat memory of the place
    // n_chat_max: how long a chat can get there when it forgets, 0 = it does not forget (see server-forget.h)
    std::string find(const server_tokens & tokens, int32_t n_have, int32_t n_ctx, bool can_cut, int32_t n_chat_max = 0);

    // false: the chat is read again. the file stays, and it is not tried again in this run
    bool load(const std::string & key, const server_chat_files_t & read, server_chat & chat, const server_chat_parts_read * parts = nullptr);

    //
    // for any thread
    //

    // answer of GET /v1/stored-chats
    json info();

    // deletes the stored chat with this key, or every stored state of the chat with this id (the other one is empty)
    // returns the number of deleted chats, -1 if a file could not be deleted
    int erase(const std::string & key, const std::string & conv_id);

    // true if the last chat found no room, or none would now
    bool full();

    //
    // which chat is in which place
    //

    struct place {
        bool is_chat = false; // a request of a chat left its tokens there
        bool pending = false; // its reply has ended and it is not written yet
        std::string key;      // the stored chat that it was loaded from
        server_chat_meta meta;
        std::shared_ptr<server_chat_job> job; // the thread that writes it, `pending` stays true until it has ended
    };

    place get_place(int id);
    void  set_place(int id, place && p);

    // the conversation id of a request, kept until its reply has ended
    void        note_conv_id(const std::string & cmpl_id, const std::string & conv_id);
    std::string get_conv_id(const std::string & cmpl_id, bool forget);

    // the adapters at the start, a chat with others is not stored
    std::vector<common_adapter_lora_info> lora;

    // free bytes of the drive, a test can put its own number here
    std::function<uint64_t()> drive_free;

    // bytes of RAM that a copy of a chat can still get, asked before every copy. a test can put its own number here
    std::function<uint64_t()> ram_free;

private:
    using entry_list = std::list<server_chat_entry>;

    std::filesystem::path path_of(const server_chat_entry & e, const char * ext) const;

    // the mutex must be held for all of these
    bool     refresh(); // false: the drive did not give the whole list, what it left out stays as it was
    uint64_t used() const;
    uint64_t size_of(const std::vector<std::string> & keys, const std::vector<server_chat_part> & kept = {}) const;
    bool     is_full() const;
    bool     remove(const server_chat_entry & e);

    // the .rows files. there are only some when AIDEV_CHAT_STORE_APPEND is or was on
    std::string rows_key(const std::string & setup, const std::string & name) const { return setup + "-" + name; }
    bool        has_rows(const server_chat_entry & e) const; // every file that it needs is there
    bool        is_named(const std::string & setup, const std::string & name, const std::vector<std::string> & keys_except) const;
    void        remove_rows(const std::string & setup, const std::vector<server_chat_part> & parts); // those that no chat names any more
    void        remove_lost_rows();

    std::atomic<bool> on = false;

    // only for the thread that runs the chats
    std::shared_ptr<server_chat_job> job; // the last one that was started
    bool has_ended = false; // a write has ended and job_ended() has not said it yet

    server_chat_store_config config;
    std::filesystem::path dir;

    std::mutex mutex_files; // held while a chat is written, loaded or deleted. always taken before `mutex`
    std::mutex mutex;       // everything below but for the places, never held during a write or a load

    entry_list entries; // the one used longest ago first
    std::map<std::string, uint64_t> rows_files; // every .rows file in the folder, rows_key() and bytes

    // the main loop asks for the places before every step. `mutex` is held while the folder is listed and files are renamed or
    // deleted, that must not hold up the loop. taken last, and never held while anything is done with a file
    std::mutex mutex_places;

    std::vector<place> places;
    std::deque<std::pair<std::string, std::string>> conv_ids; // completion id, conversation id

    uint64_t n_not_stored = 0;

    // the last chat that was not written, 0 = the last one was
    uint64_t size_wanted = 0;
    std::vector<std::string> keys_replaced; // the files that it would have replaced
    std::vector<server_chat_part> parts_kept; // but for these

    bool last_failed = false;
    int  n_failed    = 0; // in a row
};

// the one store of this process
server_chat_store & server_chat_store_get();

//
// between the store and the engine
//

// one place of the engine
struct server_chat_place {
    int id;
    llama_context * ctx_tgt;
    llama_context * ctx_dft; // can be null
    common_speculative * spec;
    server_prompt & prompt;
};

// reads the two env values and opens the store. does nothing without them
void server_chat_store_open(const common_params & params, llama_context * ctx_tgt, llama_context * ctx_dft, bool has_mtmd);

// a reply has ended and its task still exists. worked: the task has read or written tokens in this place
void server_chat_store_on_release(int id_place, const server_task & task, bool worked);

// writes the chat of an idle place. true: it is on the drive, the caller frees the place. false: it must stay
// busy: another place is working and must not wait for the drive (only with AIDEV_CHAT_STORE_ASYNC). then a thread writes the chat
// and it stays `pending`, the caller asks again before the next step
bool server_chat_store_put(const server_chat_place & place, bool retry, bool busy = false);

// true if the request goes on with the chat that is in the place
bool server_chat_store_goes_on(int id_place, const server_tokens & held, const server_task & task);

// true if the request cannot start in this place yet, because a thread still writes a chat that it needs or that is in its way
// call only when it does not go on with the chat in the place
bool server_chat_store_waits(int id_place, int32_t n_ctx, const server_task & task);

// the same for the chat of another idle place: true if the request goes on from it and it is still to be written, because the
// thread writes another chat first. id_place and prompt: of that place
bool server_chat_store_waits_for(int id_place, const server_prompt & prompt, const server_task & task);

// loads a stored chat for this request into an empty place. false: the caller clears the place, the chat is read again
bool server_chat_store_take(const server_chat_place & place, const std::string & key, const server_task & task);

//
// between the store and the http api
//

// GET /v1/stored-chats
server_http_context::handler_t server_chat_store_make_get_handler();
// DELETE /v1/stored-chats?key=<key> or ?conv_id=<id>
server_http_context::handler_t server_chat_store_make_delete_handler();

// one completion request, from its arrival until its headers are sent
// notes its X-Conversation-Id for the store, and tells an app that sent X-Aidev-Ask: 1 when the store is full
struct server_chat_store_request {
    server_chat_store_request(const server_http_req & req, server_http_res & res, const std::string & cmpl_id);
    ~server_chat_store_request();

    server_chat_store_request(const server_chat_store_request &) = delete;
    server_chat_store_request & operator=(const server_chat_store_request &) = delete;

private:
    server_http_res & res;
    bool ask = false;
};
