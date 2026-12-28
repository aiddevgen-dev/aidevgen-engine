#include "server-stream.h"
#include "server-common.h"
#include "server-http.h"
#include "server-queue.h"

#include <algorithm>
#include <chrono>
#include <deque>
#include <memory>
#include <utility>
#include <shared_mutex>

namespace {
constexpr int64_t STREAM_SESSION_TTL_SECONDS         = 300;
constexpr size_t  STREAM_SESSION_MAX_BYTES           = 4 * 1024 * 1024;
constexpr int64_t STREAM_SESSION_GC_INTERVAL_SECONDS = 60;
constexpr int64_t STREAM_READ_WAKE_INTERVAL_MS       = 200;
// stop calls that are remembered for requests which have no session yet. a choice: far more than one user can send
// while one request is checked
constexpr size_t  STREAM_STOPS_REMEMBERED            = 64;

int64_t now_seconds() {
    return std::chrono::duration_cast<std::chrono::seconds>(
        std::chrono::system_clock::now().time_since_epoch()
    ).count();
}

// for spans of time, a change of the PC's clock must not end a reply
int64_t steady_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now().time_since_epoch()
    ).count();
}
}

// owns all live sessions keyed by conversation_id, one conv = at most one live session.
// a periodic GC evicts expired ones
class stream_session_manager {
public:
    stream_session_manager();
    ~stream_session_manager();

    stream_session_manager(const stream_session_manager &)             = delete;
    stream_session_manager & operator=(const stream_session_manager &) = delete;

    // install a new session, evicting and cancelling any previous one. conversation_id must be non empty
    // n_stops_before: n_stops() when the request came in. if the id was stopped since then, the stop is meant for this
    // request: the new session is cancelled from the start, not installed, and replaces nothing
    stream_session_ptr create_or_replace(const std::string & conversation_id, std::shared_ptr<server_readers> readers, uint64_t n_stops_before = UINT64_MAX);

    // number of stop calls so far
    uint64_t n_stops() const;

    stream_session_ptr get(const std::string & conversation_id);

    std::vector<stream_session_ptr> list_all() const;

    void evict(const std::string & conversation_id);

    // evict exactly this session, a newer one of the same id stays
    void evict_own(const stream_session_ptr & session);

    void evict_and_cancel(const std::string & conversation_id);

    void start_gc();
    void stop_gc();

private:
    void gc_loop();

    mutable std::shared_mutex                           map_mu;
    std::unordered_map<std::string, stream_session_ptr> sessions; // key: conversation_id
    uint64_t                                            stops = 0;    // under map_mu
    std::deque<std::pair<uint64_t, std::string>>        recent_stops; // under map_mu, (number, conversation_id), newest last
    std::thread                                         gc_thread;
    bool                                                running;
    std::mutex                                          gc_wake_mu;
    std::condition_variable                             gc_wake_cv;
};

// process wide manager, lifecycle controlled by llama-server main() via start_gc/stop_gc
static stream_session_manager g_stream_sessions;

void server_stream_session_manager_start() {
    g_stream_sessions.start_gc();
}

void server_stream_session_manager_stop() {
    g_stream_sessions.stop_gc();
}

stream_session::stream_session(std::string conversation_id_, size_t max_bytes_, std::shared_ptr<server_readers> readers_)
    : conversation_id(std::move(conversation_id_))
    , started_ts(now_seconds())
    , readers(std::move(readers_))
    , prefix_dropped(0)
    , cap_bytes(max_bytes_)
    , done(false)
    , cancelled(false)
    , completed_ts(0) {
    buffer.reserve(64 * 1024);
}

bool stream_session::append(const char * data, size_t len) {
    if (len == 0) {
        return true;
    }
    {
        std::lock_guard<std::mutex> lock(mu);
        if (done) {
            return false;
        }
        if (len >= cap_bytes) {
            // single chunk bigger than the cap, keep only the tail that fits
            size_t skip = len - cap_bytes;
            prefix_dropped += buffer.size() + skip;
            buffer.clear();
            buffer.insert(buffer.end(), data + skip, data + len);
        } else {
            size_t needed = buffer.size() + len;
            if (needed > cap_bytes) {
                size_t to_drop = needed - cap_bytes;
                buffer.erase(buffer.begin(), buffer.begin() + to_drop);
                prefix_dropped += to_drop;
            }
            buffer.insert(buffer.end(), data, data + len);
        }
    }
    cv.notify_all();
    return true;
}

void stream_session::finalize() {
    {
        std::lock_guard<std::mutex> lock(mu);
        if (done) {
            return;
        }
        done         = true;
        completed_ts = now_seconds();
    }
    cv.notify_all();
}

stream_read_status stream_session::read_from(size_t offset,
        const std::function<bool(const char *, size_t)> & sink,
        const std::function<bool()> & should_stop) {
    std::unique_lock<std::mutex> lock(mu);
    while (true) {
        if (should_stop && should_stop()) {
            return stream_read_status::OK;
        }
        if (offset < prefix_dropped) {
            return stream_read_status::OFFSET_LOST;
        }
        size_t logical_end = prefix_dropped + buffer.size();
        if (offset < logical_end) {
            size_t local_off = offset - prefix_dropped;
            size_t n         = buffer.size() - local_off;
            // copy the available chunk under the lock, release before calling the sink
            std::vector<char> chunk(buffer.begin() + local_off, buffer.begin() + local_off + n);
            offset += n;
            lock.unlock();
            bool keep_going = sink(chunk.data(), chunk.size());
            if (!keep_going) {
                return stream_read_status::OK;
            }
            lock.lock();
            continue;
        }
        if (done) {
            return stream_read_status::OK;
        }
        // wait for new bytes, finalize, or a periodic wake to re check should_stop
        cv.wait_for(lock, std::chrono::milliseconds(STREAM_READ_WAKE_INTERVAL_MS));
    }
}

stream_read_status stream_session::read_available(size_t offset, std::string & out) const {
    std::lock_guard<std::mutex> lock(mu);
    if (offset < prefix_dropped) {
        return stream_read_status::OFFSET_LOST;
    }
    const size_t local_off = std::min(offset - prefix_dropped, buffer.size());
    out.append(buffer.begin() + local_off, buffer.end());
    return stream_read_status::OK;
}

bool stream_session::is_done() const {
    std::lock_guard<std::mutex> lock(mu);
    return done;
}

size_t stream_session::total_size() const {
    std::lock_guard<std::mutex> lock(mu);
    return prefix_dropped + buffer.size();
}

size_t stream_session::dropped_prefix() const {
    std::lock_guard<std::mutex> lock(mu);
    return prefix_dropped;
}

int64_t stream_session::completed_at() const {
    std::lock_guard<std::mutex> lock(mu);
    return completed_ts;
}

void stream_session::cancel() {
    // the should_stop closure on both the producer and any HTTP reader polls is_cancelled()
    // so flipping this is the only signal needed to unwind both sides
    cancelled.store(true, std::memory_order_release);
}

bool stream_session::is_cancelled() const {
    return cancelled.load(std::memory_order_acquire);
}

stream_session_manager::stream_session_manager()
    : running(false) {
}

stream_session_manager::~stream_session_manager() {
    stop_gc();
}

uint64_t stream_session_manager::n_stops() const {
    std::shared_lock<std::shared_mutex> lock(map_mu);
    return stops;
}

stream_session_ptr stream_session_manager::create_or_replace(const std::string & conversation_id, std::shared_ptr<server_readers> readers, uint64_t n_stops_before) {
    // evict any previous session on the same conv, this guarantees the invariant
    // "one conv = at most one live session" and propagates cancel to its producer
    stream_session_ptr previous;
    auto fresh = std::make_shared<stream_session>(conversation_id, STREAM_SESSION_MAX_BYTES, std::move(readers));
    {
        std::unique_lock<std::shared_mutex> lock(map_mu);
        for (auto stop = recent_stops.rbegin(); stop != recent_stops.rend() && stop->first > n_stops_before; ++stop) {
            if (stop->second == conversation_id) {
                fresh->cancel();
                return fresh;
            }
        }
        auto it = sessions.find(conversation_id);
        if (it != sessions.end()) {
            previous = it->second;
            it->second = fresh;
        } else {
            sessions.emplace(conversation_id, fresh);
        }
    }
    if (previous) {
        previous->cancel();
        previous->finalize();
    }
    return fresh;
}

stream_session_ptr stream_session_manager::get(const std::string & conversation_id) {
    std::shared_lock<std::shared_mutex> lock(map_mu);
    auto it = sessions.find(conversation_id);
    if (it == sessions.end()) {
        return nullptr;
    }
    return it->second;
}

std::vector<stream_session_ptr> stream_session_manager::list_all() const {
    std::vector<stream_session_ptr> out;
    std::shared_lock<std::shared_mutex> lock(map_mu);
    out.reserve(sessions.size());
    for (auto & kv : sessions) {
        out.push_back(kv.second);
    }
    return out;
}

void stream_session_manager::evict(const std::string & conversation_id) {
    stream_session_ptr s;
    {
        std::unique_lock<std::shared_mutex> lock(map_mu);
        auto it = sessions.find(conversation_id);
        if (it == sessions.end()) {
            return;
        }
        s = it->second;
        sessions.erase(it);
    }
    // finalize outside the map lock so any pending readers wake up and exit
    s->finalize();
}

void stream_session_manager::evict_own(const stream_session_ptr & session) {
    {
        std::unique_lock<std::shared_mutex> lock(map_mu);
        auto it = sessions.find(session->conversation_id);
        if (it != sessions.end() && it->second == session) {
            sessions.erase(it);
        }
    }
    session->finalize();
}

void stream_session_manager::evict_and_cancel(const std::string & conversation_id) {
    stream_session_ptr s;
    {
        std::unique_lock<std::shared_mutex> lock(map_mu);
        if (server_unread_config().grace_ms > 0) {
            recent_stops.emplace_back(++stops, conversation_id);
            if (recent_stops.size() > STREAM_STOPS_REMEMBERED) {
                recent_stops.pop_front();
            }
        }
        auto it = sessions.find(conversation_id);
        if (it == sessions.end()) {
            std::string live;
            for (const auto & kv : sessions) {
                if (!live.empty()) live += ", ";
                live += kv.first;
            }
            SRV_WRN("stop on unknown stream session, conv_id=%s matched nothing, %zu live: [%s]\n",
                    conversation_id.c_str(), sessions.size(), live.c_str());
            return;
        }
        s = it->second;
        sessions.erase(it);
    }
    // cancel first so the producer's on_complete() drain loop and any pending HTTP reader
    // observe is_cancelled() and stop pulling further output, then finalize to wake readers
    // blocked in read_from(). note: this does not interrupt the underlying generation itself,
    // which keeps running to its own natural stop condition (EOS/max_tokens)
    s->cancel();
    s->finalize();
}

void stream_session_manager::start_gc() {
    {
        std::lock_guard<std::mutex> lock(gc_wake_mu);
        if (running) {
            return;
        }
        running = true;
    }
    gc_thread = std::thread([this] { gc_loop(); });
}

void stream_session_manager::stop_gc() {
    bool was_running;
    {
        std::lock_guard<std::mutex> lock(gc_wake_mu);
        was_running = running;
        running = false;
    }
    if (was_running) {
        gc_wake_cv.notify_all();
        if (gc_thread.joinable()) {
            gc_thread.join();
        }
    }
    // finalize all live sessions so no reader ever hangs
    std::vector<stream_session_ptr> snapshot;
    {
        std::unique_lock<std::shared_mutex> lock(map_mu);
        snapshot.reserve(sessions.size());
        for (auto & kv : sessions) {
            snapshot.push_back(kv.second);
        }
        sessions.clear();
    }
    for (auto & s : snapshot) {
        s->finalize();
    }
}

void stream_session_manager::gc_loop() {
    while (true) {
        {
            std::unique_lock<std::mutex> lock(gc_wake_mu);
            gc_wake_cv.wait_for(lock,
                std::chrono::seconds(STREAM_SESSION_GC_INTERVAL_SECONDS),
                [this] { return !running; });
            if (!running) {
                return;
            }
        }
        int64_t cutoff = now_seconds() - STREAM_SESSION_TTL_SECONDS;
        std::vector<stream_session_ptr> to_drop;
        {
            std::unique_lock<std::shared_mutex> lock(map_mu);
            for (auto it = sessions.begin(); it != sessions.end(); ) {
                int64_t completed = it->second->completed_at();
                if (completed != 0 && completed <= cutoff) {
                    to_drop.push_back(it->second);
                    it = sessions.erase(it);
                } else {
                    ++it;
                }
            }
        }
        // finalize outside the map lock, idempotent if the session was already done
        for (auto & s : to_drop) {
            s->finalize();
        }
    }
}

// stream_pipe

// consumer end: read-only replay of the ring buffer, the destructor does not finalize the session
struct stream_pipe_consumer : stream_pipe {
    stream_read_status read(size_t & offset,
        const std::function<bool(const char *, size_t)> & sink,
        const std::function<bool()> & should_stop);

    // conn_closed: the reader's own connection check, it counts as a reader of the reply until the pipe is gone
    static std::shared_ptr<stream_pipe_consumer> create(stream_session_ptr session, const std::function<bool()> * conn_closed);

    ~stream_pipe_consumer() override;

private:
    stream_pipe_consumer(stream_session_ptr session, const std::function<bool()> * conn_closed);

    const std::function<bool()> * conn_closed;
};

stream_pipe::stream_pipe(stream_session_ptr session)
    : session_(std::move(session)) {
}

bool stream_pipe::is_cancelled() const {
    return session_->is_cancelled();
}

// stream_pipe_producer

stream_pipe_producer::stream_pipe_producer(stream_session_ptr session)
    : stream_pipe(std::move(session)) {
}

stream_pipe_producer::~stream_pipe_producer() {
    session_->finalize();
}

bool stream_pipe_producer::write(const char * data, size_t len) {
    return session_->append(data, len);
}

stream_pipe_producer * stream_pipe_producer::create(stream_session_ptr session) {
    return new stream_pipe_producer(std::move(session));
}

// stream_pipe_consumer

stream_pipe_consumer::stream_pipe_consumer(stream_session_ptr session, const std::function<bool()> * conn_closed)
    : stream_pipe(std::move(session))
    , conn_closed(conn_closed) {
    if (session_->readers) {
        session_->readers->attach(conn_closed, steady_ms());
    }
}

stream_pipe_consumer::~stream_pipe_consumer() {
    if (session_->readers) {
        session_->readers->detach(conn_closed, steady_ms());
    }
}

stream_read_status stream_pipe_consumer::read(size_t & offset,
        const std::function<bool(const char *, size_t)> & sink,
        const std::function<bool()> & should_stop) {
    return session_->read_from(offset, sink, should_stop);
}

std::shared_ptr<stream_pipe_consumer> stream_pipe_consumer::create(stream_session_ptr session, const std::function<bool()> * conn_closed) {
    return std::shared_ptr<stream_pipe_consumer>(new stream_pipe_consumer(std::move(session), conn_closed));
}

// helper, builds the standard error response and assigns it to a brand new http_res
static server_http_res_ptr make_error_response(int status, const std::string & message, error_type type) {
    auto res = std::make_unique<server_http_res>();
    json err = format_error_response(message, type);
    res->status = json_value(err, "code", status);
    res->content_type = "application/json; charset=utf-8";
    res->data = safe_json_to_str({{"error", err}});
    return res;
}

server_http_context::handler_t server_stream_make_get_handler() {
    return [](const server_http_req & req) -> server_http_res_ptr {
        // GET /v1/stream?conv_id=<id>&from=N replays buffered SSE bytes then blocks for live
        // bytes until the session finalizes, streamed as text/event-stream for EventSource
        std::string conv_id = req.get_param("conv_id");
        if (conv_id.empty()) {
            return make_error_response(400, "Missing conversation id in path", ERROR_TYPE_INVALID_REQUEST);
        }
        auto session = g_stream_sessions.get(conv_id);
        if (!session) {
            return make_error_response(404, "Stream not found or expired", ERROR_TYPE_NOT_FOUND);
        }
        size_t from = 0;
        std::string from_str = req.get_param("from");
        if (!from_str.empty()) {
            try {
                from = static_cast<size_t>(std::stoull(from_str));
            } catch (const std::exception &) {
                return make_error_response(400, "Invalid 'from' offset", ERROR_TYPE_INVALID_REQUEST);
            }
        }
        if (from < session->dropped_prefix()) {
            return make_error_response(400, "Stream offset lost, please restart", ERROR_TYPE_INVALID_REQUEST);
        }
        auto res = std::make_unique<server_http_res>();
        res->status = 200;
        res->content_type = "text/event-stream";
        // the next closure reads from the ring buffer at the requested offset, blocks until
        // bytes arrive or the session finalizes. exit each call after draining the available
        // chunk so set_chunked_content_provider gets a chance to flush to the socket
        auto offset_ptr = std::make_shared<size_t>(from);
        // consumer pipe: read-only, does not finalize the session on destruction
        auto pipe = stream_pipe_consumer::create(session, &req.should_stop);
        res->next = [pipe, offset_ptr, &req](std::string & output) -> bool {
            bool got_any = false;
            pipe->read(*offset_ptr,
                [&](const char * d, size_t n) {
                    output.append(d, n);
                    *offset_ptr += n;
                    got_any = true;
                    return false;
                },
                req.should_stop);
            return got_any;
        };
        return res;
    };
}

server_http_context::handler_t server_stream_make_lookup_handler() {
    return [](const server_http_req & req) -> server_http_res_ptr {
        // POST /v1/streams/lookup returns the matching sessions, only for ids the caller already
        // knows. each id matches the exact key and any "<id>::<model>" per model variant
        std::vector<std::string> requested;
        try {
            json body = json::parse(req.body);
            if (body.contains("conversation_ids") && body["conversation_ids"].is_array()) {
                for (const auto & v : body["conversation_ids"]) {
                    if (v.is_string()) {
                        std::string id = v.get<std::string>();
                        if (!id.empty()) {
                            requested.push_back(std::move(id));
                        }
                    }
                }
            }
        } catch (const std::exception & e) {
            auto res = std::make_unique<server_http_res>();
            res->status = 400;
            res->content_type = "application/json; charset=utf-8";
            res->data = safe_json_to_str({{"error", {{"message", std::string("invalid body: ") + e.what()},
                                                     {"type", "invalid_request_error"}}}});
            return res;
        }

        std::vector<stream_session_ptr> sessions;
        if (!requested.empty()) {
            auto all = g_stream_sessions.list_all();
            for (const auto & rid : requested) {
                const std::string with_sep = rid + "::";
                for (auto & s : all) {
                    if (s->conversation_id == rid ||
                        s->conversation_id.compare(0, with_sep.size(), with_sep) == 0) {
                        sessions.push_back(s);
                    }
                }
            }
        }

        json arr = json::array();
        for (auto & s : sessions) {
            if (s->readers) {
                // an app that keeps asking about a chat is still there
                s->readers->seen(steady_ms());
            }
            arr.push_back({
                {"conversation_id", s->conversation_id},
                {"is_done",         s->is_done()},
                {"total_bytes",     s->total_size()},
                {"started_at",      s->started_ts},
                {"completed_at",    s->completed_at()},
            });
        }
        auto res = std::make_unique<server_http_res>();
        res->status = 200;
        res->content_type = "application/json; charset=utf-8";
        res->data = safe_json_to_str(arr);
        return res;
    };
}

server_http_context::handler_t server_stream_make_delete_handler() {
    return [](const server_http_req & req) -> server_http_res_ptr {
        // DELETE /v1/stream?conv_id=<id> is the explicit user Stop, cancels the producer and evicts
        // the buffer. idempotent, returns 204 even if the session was already gone
        std::string conv_id = req.get_param("conv_id");
        if (conv_id.empty()) {
            return make_error_response(400, "Missing conversation id in path", ERROR_TYPE_INVALID_REQUEST);
        }
        SRV_TRC("DELETE /v1/stream conv_id=%s -> evict_and_cancel\n", conv_id.c_str());
        g_stream_sessions.evict_and_cancel(conv_id);
        auto res = std::make_unique<server_http_res>();
        res->status = 204;
        res->content_type = "application/json";
        return res;
    };
}

std::string server_stream_conv_id_from_headers(const std::map<std::string, std::string> & headers) {
    // case-insensitive scan for x-conversation-id
    static constexpr char   target[]   = "x-conversation-id";
    static constexpr size_t target_len = sizeof(target) - 1;
    for (const auto & [hk, hv] : headers) {
        if (hk.size() != target_len) continue;
        bool match = true;
        for (size_t i = 0; i < target_len; ++i) {
            char c = hk[i];
            if (c >= 'A' && c <= 'Z') c = char(c + 32);
            if (c != target[i]) { match = false; break; }
        }
        if (match) {
            return hv;
        }
    }
    return std::string();
}

//
// the chat replies in work, by the id that their pieces carry
//

// a request is listed from its start until its response is destroyed, streaming or not, with or without a session
struct listed_reply {
    bool                            ask = false; // the request carries X-Aidev-Ask: 1
    std::string                     conv_id;     // X-Conversation-Id, empty = none
    std::shared_ptr<server_readers> readers;
    stream_session_ptr              session;     // null when it has none
};

static std::mutex                                    g_listed_mu; // taken before the lock of a session or of its readers
static std::unordered_map<std::string, listed_reply> g_listed;

static server_read_state read_state_of(server_readers & readers, const stream_session * session, int64_t t_now) {
    server_read_state res = readers.state(t_now);
    res.ended = session != nullptr && (session->is_cancelled() || session->is_done());
    return res;
}

// a request waits for a place: end every reply that nobody reads at this moment. the sessions stay listed,
// what was written so far can still be read
// own: the session of the request that waits, null if it has none. a request with several prompts waits for its own
// parts, which is no reason to end them: without a reader it still has its grace time
static void end_unread_replies(const stream_session_ptr & own) {
    const int64_t grace_ms = server_unread_config().grace_ms;
    if (grace_ms == 0) {
        return;
    }
    const int64_t t_now = steady_ms();
    auto sessions = g_stream_sessions.list_all();
    sessions.erase(std::remove(sessions.begin(), sessions.end(), own), sessions.end());
    std::vector<server_read_state> states;
    states.reserve(sessions.size());
    for (const auto & s : sessions) {
        states.push_back(read_state_of(*s->readers, s.get(), t_now));
    }
    for (size_t i : server_replies_to_end(states, grace_ms)) {
        SRV_WRN("reply ended: nobody reads it and another request waits for a place, conv_id=%s\n", sessions[i]->conversation_id.c_str());
        sessions[i]->cancel();
    }
}

std::unique_ptr<server_task_result_place_taken> server_stream_before_defer(
        const server_task & task,
        size_t n_waiting,
        const std::function<std::vector<server_place>()> & get_places) {
    // every part of one request carries the same id
    const std::string & own_id = task.params.oaicompat_cmpl_id;

    stream_session_ptr own_session;
    {
        std::lock_guard<std::mutex> lock(g_listed_mu);
        const auto it = g_listed.find(own_id);
        if (it != g_listed.end()) {
            own_session = it->second.session;
        }
    }
    end_unread_replies(own_session);

    if (!server_unread_config().ask) {
        return nullptr;
    }

    std::lock_guard<std::mutex> lock(g_listed_mu);

    const auto it_task = g_listed.find(own_id);
    if (it_task == g_listed.end() || !it_task->second.ask) {
        return nullptr;
    }

    const listed_reply & asking = it_task->second;

    auto places = get_places();
    const int64_t t_now = steady_ms();
    for (auto & place : places) {
        const auto it = g_listed.find(place.id);
        if (!place.busy || it == g_listed.end()) {
            continue;
        }
        const listed_reply & reply = it->second;
        // an earlier part of this very request: its next part waits for it, an answer now would end the whole request
        const bool is_own = place.id == own_id;
        // the next request of the same chat replaces its running reply. it is posted a moment before it does so,
        // see start_session(), and the user must not be asked about that reply
        const bool is_replaced = task.params.stream && reply.session && reply.conv_id == asking.conv_id;

        place.read    = !is_own && !is_replaced && server_reply_is_read(read_state_of(*reply.readers, reply.session.get(), t_now));
        place.conv_id = reply.conv_id;
    }
    if (!server_ask_is_due(places)) {
        return nullptr;
    }

    SRV_INF("every place is taken by a reply that is read, the app is asked, id_task = %d\n", task.id);

    auto res = std::make_unique<server_task_result_place_taken>();
    res->id    = task.id;
    res->error = server_place_taken_error(places, n_waiting);
    return res;
}

static stream_pipe_producer * server_stream_create_spipe(
        const std::map<std::string, std::string> & headers,
        const std::shared_ptr<server_readers> & readers,
        uint64_t n_stops_before,
        stream_session_ptr & session) {
    std::string conversation_id = server_stream_conv_id_from_headers(headers);
    SRV_TRC("conv_id=%s (empty=%d)\n", conversation_id.c_str(), conversation_id.empty() ? 1 : 0);
    if (conversation_id.empty()) {
        return nullptr;
    }
    session = g_stream_sessions.create_or_replace(conversation_id, readers, n_stops_before);
    return stream_pipe_producer::create(session);
}

//
// server_res_spipe
//

server_res_spipe::~server_res_spipe() {
    leave();
    if (!listed_id.empty()) {
        std::lock_guard<std::mutex> lock(g_listed_mu);
        g_listed.erase(listed_id);
    }
}

void server_res_spipe::set_req(const server_http_req * req, const std::string & cmpl_id) {
    this->req = req;

    const auto & config = server_unread_config();
    if (config.grace_ms > 0 || config.ask) {
        readers = std::make_shared<server_readers>();
        readers->attach(&req->should_stop, steady_ms());
        conn = &req->should_stop;
    }
    if (readers && !cmpl_id.empty()) {
        listed_reply reply;
        reply.ask     = server_ask_from_headers(req->headers);
        reply.conv_id = server_stream_conv_id_from_headers(req->headers);
        reply.readers = readers;
        std::lock_guard<std::mutex> lock(g_listed_mu);
        g_listed[cmpl_id] = std::move(reply);
        listed_id = cmpl_id;
    }

    if (config.grace_ms > 0) {
        // the session is made later, see start_session()
        n_stops_before = g_stream_sessions.n_stops();
    } else {
        make_session(UINT64_MAX);
    }
}

void server_res_spipe::start_session() {
    // with the rule off the session was the first step of the request
    if (server_unread_config().grace_ms > 0) {
        make_session(n_stops_before);
    }
}

void server_res_spipe::make_session(uint64_t n_stops) {
    // optionally attach spipe to the response when X-Conversation-Id is present
    spipe.reset(server_stream_create_spipe(req->headers, readers, n_stops, session));
    if (session && !listed_id.empty()) {
        std::lock_guard<std::mutex> lock(g_listed_mu);
        g_listed[listed_id].session = session;
    }
}

void server_res_spipe::leave() {
    if (conn != nullptr) {
        readers->detach(conn, steady_ms());
        conn = nullptr;
    }
}

bool server_res_spipe::conn_alive() {
    GGML_ASSERT(req != nullptr);
    return !req->should_stop();
}

bool server_res_spipe::first_wait_over() {
    // the header protects a reply only from its first result on: before that a closed connection ends the request
    if (!conn_alive()) {
        return true;
    }
    return server_unread_config().grace_ms > 0 && spipe && spipe->is_cancelled();
}

bool server_res_spipe::should_stop() {
    if (spipe) {
        const int64_t grace_ms = server_unread_config().grace_ms;
        if (grace_ms > 0 && !spipe->is_cancelled()) {
            const int64_t t_now = steady_ms();
            if (server_reply_is_left(read_state_of(*readers, session.get(), t_now), t_now, grace_ms)) {
                // the session stays listed: what was written so far can still be read
                SRV_WRN("reply ended: nobody read it for %.1f s, conv_id=%s\n", grace_ms / 1000.0, session->conversation_id.c_str());
                session->cancel();
            }
        }
        // note: if DELETE /v1/stream is called for this conv, is_cancelled() will be true
        return spipe->is_cancelled();
    } else {
        return !conn_alive();
    }
}

void server_res_spipe::on_complete() {
    // from here on only a reader of GET /v1/stream can follow the reply
    leave();
    if (!spipe || next_finished) {
        return;
    }
    // an empty next_orig means set_next() never ran: the request failed before streaming
    // started, typically a params validation throw. evict the session installed for it
    // so the failed request leaves nothing behind for discovery or replay
    if (!next_orig) {
        if (server_unread_config().grace_ms > 0) {
            g_stream_sessions.evict_own(session);
        } else {
            g_stream_sessions.evict(server_stream_conv_id_from_headers(req->headers));
        }
        return;
    }
    std::string chunk;
    while (!spipe->is_cancelled()) {
        chunk.clear();
        bool has_next = next_orig(chunk);
        if (!chunk.empty()) {
            spipe->write(chunk.data(), chunk.size());
        }
        if (!has_next) {
            break;
        }
    }
}

void server_res_spipe::set_next(std::function<bool(std::string &)> next_fn) {
    next_orig = std::move(next_fn);
    next = [this](std::string & out) {
        bool has_next = next_orig(out);
        if (spipe) {
            // if spipe is set, tee-style pipe input to both HTTP and spipe
            spipe->write(out.data(), out.size());
        }
        if (!has_next) {
            next_finished = true;
        }
        return has_next;
    };
}
