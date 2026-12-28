#include "server-unread.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

// how long a reply goes on without a reader. a choice, not a measurement: longer than the reload of a page takes,
// so that a reload finds its reply still running
static constexpr double UNREAD_GRACE_DEFAULT_SECONDS = 30.0;

// larger values mean the same as this one (about 31 years), it keeps the sum with a clock value in range
static constexpr double UNREAD_GRACE_MAX_SECONDS = 1e9;

static constexpr int PLACE_TAKEN_STATUS = 409;

int64_t server_unread_grace_from_text(const char * text) {
    double seconds = UNREAD_GRACE_DEFAULT_SECONDS;
    if (text != nullptr && *text != '\0') {
        char * end = nullptr;
        const double parsed = strtod(text, &end);
        if (end != text && *end == '\0' && !std::isnan(parsed)) {
            seconds = parsed;
        }
    }
    if (seconds <= 0.0) {
        return 0;
    }
    // at least 1 ms: a value above 0 never means "off"
    return std::max<int64_t>(1, (int64_t) (std::min(seconds, UNREAD_GRACE_MAX_SECONDS) * 1000.0));
}

bool server_ask_from_text(const char * text) {
    return text == nullptr || strcmp(text, "0") != 0;
}

server_unread_switches & server_unread_config() {
    static server_unread_switches switches = {
        server_unread_grace_from_text(getenv("AIDEV_UNREAD_GRACE")),
        server_ask_from_text(getenv("AIDEV_ASK")),
    };
    return switches;
}

bool server_ask_from_headers(const std::map<std::string, std::string> & headers) {
    static const std::string target = "x-aidev-ask";
    for (const auto & [key, value] : headers) {
        const bool match = key.size() == target.size() && std::equal(key.begin(), key.end(), target.begin(), [](char a, char b) {
            return (a >= 'A' && a <= 'Z' ? char(a + 32) : a) == b;
        });
        if (match) {
            return value == "1";
        }
    }
    return false;
}

bool server_reply_is_read(const server_read_state & state) {
    return !state.ended && state.n_open > 0;
}

bool server_reply_is_left(const server_read_state & state, int64_t t_now, int64_t grace_ms) {
    return grace_ms > 0 && !state.ended && state.n_open == 0 && t_now - state.t_last_read >= grace_ms;
}

std::vector<size_t> server_replies_to_end(const std::vector<server_read_state> & states, int64_t grace_ms) {
    std::vector<size_t> res;
    if (grace_ms <= 0) {
        return res;
    }
    for (size_t i = 0; i < states.size(); i++) {
        if (!states[i].ended && states[i].n_open == 0) {
            res.push_back(i);
        }
    }
    return res;
}

void server_readers::attach(const closed_fn * is_closed, int64_t t_now) {
    std::lock_guard<std::mutex> lock(mu);
    conns.push_back(is_closed);
    t_last_read = std::max(t_last_read, t_now);
}

void server_readers::detach(const closed_fn * is_closed, int64_t t_now) {
    std::lock_guard<std::mutex> lock(mu);
    const auto it = std::find(conns.begin(), conns.end(), is_closed);
    if (it == conns.end()) {
        return;
    }
    conns.erase(it);
    t_last_read = std::max(t_last_read, t_now);
}

void server_readers::seen(int64_t t_now) {
    std::lock_guard<std::mutex> lock(mu);
    t_last_read = std::max(t_last_read, t_now);
}

server_read_state server_readers::state(int64_t t_now) {
    // the checks run under the lock: detach() waits for them, so a connection never goes away while it is asked
    std::lock_guard<std::mutex> lock(mu);
    server_read_state res;
    for (const auto * is_closed : conns) {
        if (!(*is_closed)()) {
            res.n_open++;
        }
    }
    if (res.n_open > 0) {
        t_last_read = std::max(t_last_read, t_now);
    }
    res.t_last_read = t_last_read;
    return res;
}

bool server_ask_is_due(const std::vector<server_place> & places) {
    return !places.empty() && std::all_of(places.begin(), places.end(), [](const server_place & place) {
        return place.busy && place.read;
    });
}

json server_place_taken_error(const std::vector<server_place> & places, size_t n_waiting) {
    json busy = json::array();
    for (const auto & place : places) {
        busy.push_back({
            {"place",           place.id_slot},
            {"id",              place.id},
            {"conv_id",         place.conv_id.empty() ? json(nullptr) : json(place.conv_id)},
            {"stream",          place.stream},
            {"phase",           place.writing ? "writing" : "reading"},
            {"tokens_written",  place.tokens_written},
            {"seconds_running", std::round(place.seconds_running * 10.0) / 10.0},
            {"max_tokens",      place.max_tokens},
        });
    }
    return json {
        {"code",    PLACE_TAKEN_STATUS},
        {"type",    "place_taken_error"},
        {"message", "Every chat place is busy with a reply that is still being read."},
        {"places",  places.size()},
        {"waiting", n_waiting},
        {"busy",    busy},
    };
}
