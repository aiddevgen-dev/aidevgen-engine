#pragma once

#include "server-http.h"
#include "server-unread.h"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

// streaming buffer for one generation, survives HTTP disconnect. the producer appends SSE bytes,
// readers drain from any offset via read_from. keyed by conversation_id, one conv = one live session

enum class stream_read_status {
    OK,
    OFFSET_LOST,
};

struct stream_session {
    std::string conversation_id;
    int64_t     started_ts; // unix seconds at construction

    // who reads this reply, shared with the response that makes it. it has its own lock. null when nobody asks for it
    const std::shared_ptr<server_readers> readers;

    stream_session(std::string conversation_id_, size_t max_bytes_, std::shared_ptr<server_readers> readers_ = nullptr);
    stream_session(const stream_session &)             = delete;
    stream_session & operator=(const stream_session &) = delete;

    bool append(const char * data, size_t len);

    void finalize();

    // drain from offset into sink, blocking for more bytes or finalize. OFFSET_LOST if offset
    // fell below the dropped prefix
    stream_read_status read_from(size_t offset,
        const std::function<bool(const char *, size_t)> & sink,
        const std::function<bool()> & should_stop);

    // append what is buffered from offset to out without waiting. OFFSET_LOST if offset fell below the dropped prefix
    stream_read_status read_available(size_t offset, std::string & out) const;

    bool    is_done() const;
    bool    is_cancelled() const;
    size_t  total_size() const;     // bytes that ever entered the session
    size_t  dropped_prefix() const; // bytes evicted from the front due to cap
    int64_t completed_at() const;   // 0 while alive, unix seconds after finalize

    void cancel();

private:
    mutable std::mutex      mu;
    std::condition_variable cv;
    std::vector<char>       buffer;
    size_t                  prefix_dropped;
    size_t                  cap_bytes;
    bool                    done;
    std::atomic<bool>       cancelled; // polled lock-free by the should_stop closure, no mu
    int64_t                 completed_ts;
};

using stream_session_ptr = std::shared_ptr<stream_session>;

// base of the producer/consumer pipe ends. virtual dtor so each runs its own teardown:
// the producer finalizes the session, the consumer leaves it untouched
struct stream_pipe {
    virtual ~stream_pipe() = default;

    bool is_cancelled() const;

protected:
    explicit stream_pipe(stream_session_ptr session);

    stream_session_ptr session_;
};

// producer end: writes chunks into the ring buffer and owns the session lifetime, finalizing it
// on destruction.
struct stream_pipe_producer : stream_pipe {
    ~stream_pipe_producer() override;

    bool write(const char * data, size_t len);

    static stream_pipe_producer * create(stream_session_ptr session);

private:
    explicit stream_pipe_producer(stream_session_ptr session);
};

void server_stream_session_manager_start();
void server_stream_session_manager_stop();

// route handler factories wired under /v1/stream/* by server.cpp
// child-side handlers for the resumable stream routes. the conv id travels in the conv_id
// query string because it can embed a model name containing slashes (org/repo), which the
// decoded path would split before the param is captured
server_http_context::handler_t server_stream_make_get_handler();
// POST /v1/streams/lookup with body {"conversation_ids": [...]}: only answers for ids the
// caller already owns (Llama Chat passes the convs visible in its sidebar), the server never
// lists ids it has not been asked about, so a random caller cannot enumerate live sessions
server_http_context::handler_t server_stream_make_lookup_handler();
server_http_context::handler_t server_stream_make_delete_handler();

// the main loop calls this right before a request is put aside because no place is free:
// replies that nobody reads end now, their places are free after the next step
// if the request asked for it and every place is taken by a reply that is read, returns the 409 answer for it,
// and it must not be put aside. nullptr = it waits, as always
std::unique_ptr<server_task_result_place_taken> server_stream_before_defer(
        const server_task & task,
        size_t n_waiting,
        const std::function<std::vector<server_place>()> & get_places);

// extract the X-Conversation-Id header value (case-insensitive), empty when absent
std::string server_stream_conv_id_from_headers(const std::map<std::string, std::string> & headers);

// implement tee-style pipe (spipe) for "stream replay" functionality
struct server_res_spipe : server_http_res {
private:
    // if set, the stream survives a client disconnect:
    // connection kept alive, output is forwarded to spipe and reuse later
    std::unique_ptr<stream_pipe_producer> spipe;
    // if spipe is set, use this next_orig to implement tee-style pipe
    std::function<bool(std::string &)> next_orig;
    const server_http_req * req = nullptr;
    // set once next_orig reports no more data, so on_complete() doesn't re-drain a finished stream
    bool next_finished = false;

    // the session behind spipe, null when there is none
    stream_session_ptr session;
    // the connection of this request and the later readers of its session, null when both rules are off
    std::shared_ptr<server_readers> readers;
    // the reply is listed under this id for the question "who holds the places", empty when it is not
    std::string listed_id;
    // stop calls seen by the server when this request came in, see start_session()
    uint64_t n_stops_before = 0;

    // this request's connection check while it counts as a reader, else null. only http threads of this request use it
    const std::function<bool()> * conn = nullptr;

    // this request's connection is done with, it must not be asked again
    void leave();
    void make_session(uint64_t n_stops);

public:
    server_res_spipe() = default;
    ~server_res_spipe() override;

    // cmpl_id: the id that every piece of a chat reply carries, empty for anything that is not a chat reply
    void set_req(const server_http_req * req, const std::string & cmpl_id = "");
    // attach a session when X-Conversation-Id is present. call once the request is known to stream and was posted,
    // so that a request that does not stream or is refused never touches the session of a running reply
    void start_session();
    bool conn_alive();
    // for the wait before the first result: over when the connection is closed or the reply was stopped
    bool first_wait_over();
    bool should_stop();
    void on_complete() override;
    void set_next(std::function<bool(std::string &)> next_fn);
};
