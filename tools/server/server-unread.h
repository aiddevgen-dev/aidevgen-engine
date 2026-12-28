#pragma once

#include "server-task.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <vector>

// who still reads a reply, and what follows from it:
// - a reply that nobody reads ends by itself after a while, and at once when another request needs its place
// - a request with the header "X-Aidev-Ask: 1" is answered with 409 when every place is taken by a reply that is read
// the rules are plain functions of plain values: no session, no slot and no clock is known here

struct server_unread_switches {
    // AIDEV_UNREAD_GRACE in seconds, kept in ms. how long a reply without a reader goes on. 0 = no reply is ever
    // ended for lack of a reader, and sessions are made and waited for as they were before this rule existed
    int64_t grace_ms;
    // AIDEV_ASK=0: the header X-Aidev-Ask is ignored
    bool ask;
};

int64_t server_unread_grace_from_text(const char * text); // nullptr, empty or not a number = the default
bool    server_ask_from_text(const char * text);

// read from the environment at the first call. a reference, so that a test can set the values before it starts threads
server_unread_switches & server_unread_config();

// true for the header "X-Aidev-Ask: 1" (name case-insensitive), false for any other value or without the header
bool server_ask_from_headers(const std::map<std::string, std::string> & headers);

// what is known about the readers of one reply at one moment
struct server_read_state {
    bool    ended       = false; // cancelled or complete
    int     n_open      = 0;     // open connections: the one that asked for the reply, and every reader of GET /v1/stream
    int64_t t_last_read = 0;     // ms, the last moment somebody was there: an open connection, or a lookup of the id
};

// somebody reads it right now
bool server_reply_is_read(const server_read_state & state);

// nobody has been there for grace_ms, so the reply ends by itself. never with grace_ms = 0
bool server_reply_is_left(const server_read_state & state, int64_t t_now, int64_t grace_ms);

// a request waits for a place: the replies (by index) that end at once because nobody reads them right now.
// a lookup is no reader here: the request that waits counts for more. none with grace_ms = 0
std::vector<size_t> server_replies_to_end(const std::vector<server_read_state> & states, int64_t grace_ms);

// the open connections of one reply. every field is guarded by mu: http threads attach and detach,
// the server's main loop and lookups ask from their own threads
class server_readers {
public:
    using closed_fn = std::function<bool()>; // the connection's own check, true once the peer is gone

    void attach(const closed_fn * is_closed, int64_t t_now);
    // must run before the connection goes away, nothing calls is_closed after it returns. harmless when not attached
    void detach(const closed_fn * is_closed, int64_t t_now);
    // the id of the reply was looked up
    void seen(int64_t t_now);

    // asks every attached connection. `ended` is left for the caller, it is not known here
    server_read_state state(int64_t t_now);

private:
    std::mutex                     mu;
    std::vector<const closed_fn *> conns;
    int64_t                        t_last_read = 0;
};

// what one place (slot) works on, as plain values
struct server_place {
    int  id_slot = 0;
    bool busy    = false; // works on a request of any kind
    bool read    = false; // that request is a chat reply, and somebody reads it

    std::string id;              // the id that every piece of the reply carries
    std::string conv_id;         // X-Conversation-Id of the request, empty = none
    bool        stream          = false;
    bool        writing         = false; // false = the chat is still read in
    int64_t     tokens_written  = 0;
    double      seconds_running = 0.0;
    int32_t     max_tokens      = -1;    // the request's own output limit, -1 = none
};

// every place is taken by a reply that is read: only then is the app asked, in every other case the request waits
bool server_ask_is_due(const std::vector<server_place> & places);

// the error object of the 409 answer, n_waiting = requests that already wait for a place
json server_place_taken_error(const std::vector<server_place> & places, size_t n_waiting);

// the 409 answer on its way from the main loop to the http thread
struct server_task_result_place_taken : server_task_result {
    json error;

    virtual bool is_error() override {
        return true;
    }

    virtual json to_json() override {
        return error;
    }
};
