#include "testing.h"

#include "../tools/server/server-stream.h"
#include "../tools/server/server-unread.h"

#include <atomic>
#include <chrono>
#include <climits>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <thread>
#include <vector>

// replies that nobody reads, and the question to the app when every place is taken. no model, no socket

//
// the rules, on plain values
//

static server_read_state make_state(int n_open, int64_t t_last_read, bool ended = false) {
    server_read_state res;
    res.n_open      = n_open;
    res.t_last_read = t_last_read;
    res.ended       = ended;
    return res;
}

static void test_switches(testing & t) {
    t.assert_equal("grace: not set",      (int64_t) 30000, server_unread_grace_from_text(nullptr));
    t.assert_equal("grace: empty",        (int64_t) 30000, server_unread_grace_from_text(""));
    t.assert_equal("grace: no number",    (int64_t) 30000, server_unread_grace_from_text("soon"));
    t.assert_equal("grace: number + text",(int64_t) 30000, server_unread_grace_from_text("5s"));
    t.assert_equal("grace: 5",            (int64_t) 5000,  server_unread_grace_from_text("5"));
    t.assert_equal("grace: 0.5",          (int64_t) 500,   server_unread_grace_from_text("0.5"));
    t.assert_equal("grace: 0 is off",     (int64_t) 0,     server_unread_grace_from_text("0"));
    t.assert_equal("grace: below 0",      (int64_t) 0,     server_unread_grace_from_text("-3"));
    t.assert_true ("grace: tiny is not off", server_unread_grace_from_text("0.0000001") > 0);
    t.assert_true ("grace: huge stays in range", server_unread_grace_from_text("1e300") > 0 && server_unread_grace_from_text("1e300") < INT64_MAX / 4);

    t.assert_true("ask: not set", server_ask_from_text(nullptr));
    t.assert_true("ask: 1",       server_ask_from_text("1"));
    t.assert_true("ask: 0",      !server_ask_from_text("0"));

    t.assert_true("header: 1",          server_ask_from_headers({{"X-Aidev-Ask", "1"}}));
    t.assert_true("header: lower case", server_ask_from_headers({{"x-aidev-ask", "1"}}));
    t.assert_true("header: 0",         !server_ask_from_headers({{"X-Aidev-Ask", "0"}}));
    t.assert_true("header: true",      !server_ask_from_headers({{"X-Aidev-Ask", "true"}}));
    t.assert_true("header: other name",!server_ask_from_headers({{"X-Aidev-Asks", "1"}, {"X-Aidev-As", "1"}}));
    t.assert_true("header: none",      !server_ask_from_headers({}));
}

static void test_left(testing & t) {
    const int64_t grace = 30000;
    t.assert_true("open connection, long ago",  !server_reply_is_left(make_state(1, 0),           1000000, grace));
    t.assert_true("nobody, 1 ms before the end",!server_reply_is_left(make_state(0, 5000),        34999,   grace));
    t.assert_true("nobody, at the end",          server_reply_is_left(make_state(0, 5000),        35000,   grace));
    t.assert_true("already ended",              !server_reply_is_left(make_state(0, 5000, true),  99999,   grace));
    t.assert_true("switched off",               !server_reply_is_left(make_state(0, 0),           INT64_MAX / 2, 0));

    t.assert_true("read: open",       server_reply_is_read(make_state(1, 0)));
    t.assert_true("read: two open",   server_reply_is_read(make_state(2, 0)));
    t.assert_true("read: none open", !server_reply_is_read(make_state(0, 1000)));
    t.assert_true("read: ended",     !server_reply_is_read(make_state(1, 1000, true)));
}

static void test_to_end(testing & t) {
    const std::vector<server_read_state> states = {
        make_state(1, 100),        // read
        make_state(0, 100),        // nobody, for a while
        make_state(0, 100, true),  // ended already
        make_state(0, 999999),     // nobody, looked up just now: still ends, a request waits
        make_state(2, 0),          // read twice
    };
    t.assert_true("only the unread ones", server_replies_to_end(states, 30000) == std::vector<size_t>({1, 3}));
    t.assert_true("switched off",         server_replies_to_end(states, 0).empty());
    t.assert_true("no session",           server_replies_to_end({}, 30000).empty());
}

static server_place make_place(int id_slot, bool busy, bool read) {
    server_place res;
    res.id_slot = id_slot;
    res.busy    = busy;
    res.read    = read;
    return res;
}

static void test_ask(testing & t) {
    t.assert_true("one place, read",          server_ask_is_due({make_place(0, true, true)}));
    t.assert_true("two places, both read",    server_ask_is_due({make_place(0, true, true), make_place(1, true, true)}));
    t.assert_true("one of two is free",      !server_ask_is_due({make_place(0, true, true), make_place(1, false, false)}));
    t.assert_true("one of two is not read",  !server_ask_is_due({make_place(0, true, true), make_place(1, true, false)}));
    t.assert_true("one place, other work",   !server_ask_is_due({make_place(0, true, false)}));
    t.assert_true("no place",                !server_ask_is_due({}));

    auto place = make_place(0, true, true);
    place.id              = "chatcmpl-9aXk2";
    place.conv_id         = "c81f0b6e";
    place.stream          = true;
    place.writing         = true;
    place.tokens_written  = 812;
    place.seconds_running = 41.4837;
    auto other = make_place(1, true, true);
    other.id         = "chatcmpl-b";
    other.max_tokens = 64;

    server_task_result_place_taken res;
    res.error = server_place_taken_error({place, other}, 3);
    t.assert_true("is an error", res.is_error());
    t.assert_equal("body", std::string(
        R"({"code":409,"type":"place_taken_error","message":"Every chat place is busy with a reply that is still being read.",)"
        R"("places":2,"waiting":3,"busy":[)"
        R"({"place":0,"id":"chatcmpl-9aXk2","conv_id":"c81f0b6e","stream":true,"phase":"writing","tokens_written":812,"seconds_running":41.5,"max_tokens":-1},)"
        R"({"place":1,"id":"chatcmpl-b","conv_id":null,"stream":false,"phase":"reading","tokens_written":0,"seconds_running":0.0,"max_tokens":64}]})"),
        safe_json_to_str(res.to_json()));
}

static void test_readers(testing & t) {
    std::atomic<bool> gone_a = false;
    std::atomic<bool> gone_b = false;
    const std::function<bool()> a = [&]() { return gone_a.load(); };
    const std::function<bool()> b = [&]() { return gone_b.load(); };

    server_readers readers;
    t.assert_equal("nobody yet", 0, readers.state(1).n_open);
    readers.attach(&a, 10);
    readers.attach(&b, 20);
    t.assert_equal("two open", 2, readers.state(30).n_open);
    gone_a = true;
    t.assert_equal("one closed, not yet detached", 1, readers.state(40).n_open);
    gone_b = true;
    t.assert_equal("both closed", 0, readers.state(50).n_open);
    t.assert_equal("last seen open", (int64_t) 40, readers.state(60).t_last_read);
    readers.detach(&a, 70);
    t.assert_equal("detached", (int64_t) 70, readers.state(80).t_last_read);
    readers.detach(&a, 90);
    t.assert_equal("a second detach changes nothing", (int64_t) 70, readers.state(95).t_last_read);
    readers.detach(&b, 100);
    readers.seen(200);
    t.assert_equal("looked up", (int64_t) 200, readers.state(210).t_last_read);

    // connections come and go while another thread asks: a check must never run after its detach
    std::atomic<bool> stop  = false;
    std::atomic<int>  wrong = 0;
    std::thread asks([&]() {
        while (!stop) {
            readers.state(300);
        }
    });
    std::vector<std::thread> threads;
    for (int i = 0; i < 4; i++) {
        threads.emplace_back([&]() {
            for (int k = 0; k < 2000; k++) {
                std::atomic<bool> alive = true;
                const std::function<bool()> conn = [&]() {
                    if (!alive) {
                        wrong++;
                    }
                    return false;
                };
                readers.attach(&conn, 300);
                readers.detach(&conn, 300);
                alive = false;
            }
        });
    }
    for (auto & th : threads) {
        th.join();
    }
    stop = true;
    asks.join();
    t.assert_equal("no check after a detach", 0, wrong.load());
    t.assert_equal("all gone", 0, readers.state(400).n_open);
}

//
// the same rules on real sessions: a request whose connection is a flag, a reply that writes until it is told to stop
//

struct fake_request {
    std::atomic<bool>     closed = false;
    std::function<bool()> is_closed;
    server_http_req       req;

    fake_request(std::map<std::string, std::string> headers, std::map<std::string, std::string> params = {}, std::string body = "")
        : is_closed([this]() { return closed.load(); })
        , req{std::move(params), std::move(headers), "", "", std::move(body), {}, is_closed} {
    }
};

static json lookup(const std::string & conv_id) {
    static const auto handler = server_stream_make_lookup_handler();
    fake_request r({}, {}, safe_json_to_str(json {{"conversation_ids", json::array({conv_id})}}));
    return json::parse(handler(r.req)->data);
}

static bool is_listed(const std::string & conv_id) {
    return !lookup(conv_id).empty();
}

static bool is_running(const std::string & conv_id) {
    const json found = lookup(conv_id);
    return !found.empty() && !found[0]["is_done"].get<bool>();
}

static void stop_call(const std::string & conv_id) {
    static const auto handler = server_stream_make_delete_handler();
    fake_request r({}, {{"conv_id", conv_id}});
    handler(r.req);
}

static void sleep_ms(int ms) {
    std::this_thread::sleep_for(std::chrono::milliseconds(ms));
}

// wait for a condition with a generous limit, so that a busy PC does not fail the test
static bool wait_until(const std::function<bool()> & cond, int limit_ms = 10000) {
    const auto t_end = std::chrono::steady_clock::now() + std::chrono::milliseconds(limit_ms);
    while (std::chrono::steady_clock::now() < t_end) {
        if (cond()) {
            return true;
        }
        sleep_ms(5);
    }
    return cond();
}

struct fake_reply {
    fake_request                      request;
    std::unique_ptr<server_res_spipe> res = std::make_unique<server_res_spipe>();
    std::thread                       drain;
    std::atomic<bool>                 finished = false;

    fake_reply(const std::string & cmpl_id, std::map<std::string, std::string> headers, bool stream = true)
        : request(std::move(headers)) {
        res->set_req(&request.req, cmpl_id);
        if (stream) {
            res->start_session();
        }
    }

    // from the first result on: a piece every few ms, without end
    void write() {
        res->set_next([r = res.get()](std::string & out) {
            if (r->should_stop()) {
                return false;
            }
            sleep_ms(2);
            out = "data: x\n\n";
            return true;
        });
        std::string out;
        res->next(out);
    }

    // the client goes away, the server goes on with the reply on the thread of the request
    void leave_behind() {
        request.closed = true;
        drain = std::thread([this]() {
            res->on_complete();
            res.reset();
            finished = true;
        });
    }

    ~fake_reply() {
        if (drain.joinable()) {
            drain.join();
        }
    }
};

static std::map<std::string, std::string> conv(const std::string & id, bool ask = false) {
    std::map<std::string, std::string> res = {{"X-Conversation-Id", id}};
    if (ask) {
        res["X-Aidev-Ask"] = "1";
    }
    return res;
}

static server_task make_task(const std::string & cmpl_id) {
    server_task task(SERVER_TASK_TYPE_COMPLETION);
    task.id = 7;
    task.params.oaicompat_cmpl_id = cmpl_id;
    return task;
}

// one busy place for each id, "" = a free place
static std::unique_ptr<server_task_result_place_taken> before_defer(const std::string & cmpl_id, const std::vector<std::string> & ids) {
    return server_stream_before_defer(make_task(cmpl_id), 0, [&]() {
        std::vector<server_place> places;
        for (const auto & id : ids) {
            places.push_back(make_place((int) places.size(), !id.empty(), false));
            places.back().id = id;
        }
        return places;
    });
}

static void test_unread_ends(testing & t) {
    server_unread_config() = {300, true};
    {
        fake_reply a("a", conv("u1"));
        a.write();
        t.assert_true("runs while read", is_running("u1"));
        a.leave_behind();
        t.assert_true("goes on at first", !a.finished);
        t.assert_true("ends by itself", wait_until([&]() { return a.finished.load(); }));
        const json found = lookup("u1");
        t.assert_true("still listed, as done", !found.empty() && found[0]["is_done"].get<bool>());

        // what was written so far can still be read
        fake_request r({}, {{"conv_id", "u1"}, {"from", "0"}});
        auto res = server_stream_make_get_handler()(r.req);
        std::string out;
        res->next(out);
        t.assert_true("still readable", out.rfind("data: x", 0) == 0);
    }
    {
        // a reader keeps it, however long
        fake_reply a("a", conv("u2"));
        a.write();
        fake_request r({}, {{"conv_id", "u2"}, {"from", "0"}});
        auto reader = server_stream_make_get_handler()(r.req);
        a.leave_behind();
        sleep_ms(900);
        t.assert_true("read by a second connection", !a.finished);
        reader.reset();
        t.assert_true("ends after the reader has left", wait_until([&]() { return a.finished.load(); }));
    }
    {
        // so does an app that keeps asking about it
        fake_reply a("a", conv("u3"));
        a.write();
        a.leave_behind();
        for (int i = 0; i < 45; i++) {
            lookup("u3");
            sleep_ms(20);
        }
        t.assert_true("asked about", !a.finished);
        t.assert_true("ends when nobody asks any more", wait_until([&]() { return a.finished.load(); }));
    }
    {
        // without the header the connection is all there is
        fake_reply a("a", {});
        a.write();
        t.assert_true("no session: goes on", !a.res->should_stop());
        a.request.closed = true;
        t.assert_true("no session: ends with its connection", a.res->should_stop());
    }
}

static void test_waiting_request(testing & t) {
    server_unread_config() = {3600 * 1000, true};
    fake_reply a("a", conv("w1"));
    fake_reply b("b", conv("w2"));
    a.write();
    b.write();
    a.leave_behind();
    lookup("w1");
    sleep_ms(100);
    t.assert_true("left behind, goes on", !a.finished);
    t.assert_true("no answer for a request that did not ask", before_defer("other", {"a", "b"}) == nullptr);
    t.assert_true("the unread one ends at once", wait_until([&]() { return a.finished.load(); }));
    t.assert_true("and stays listed", is_listed("w1"));
    t.assert_true("the one that is read goes on", !b.res->should_stop() && is_running("w2"));
}

static void test_first_wait(testing & t) {
    server_unread_config() = {30000, true};
    {
        fake_reply a("a", conv("f1"));
        t.assert_true("waits", !a.res->first_wait_over());
        stop_call("f1x");
        t.assert_true("stop of another id", !a.res->first_wait_over());
        stop_call("f1");
        t.assert_true("stopped", a.res->first_wait_over());
    }
    {
        fake_reply a("a", conv("f2"));
        a.request.closed = true;
        t.assert_true("connection closed", a.res->first_wait_over());
    }
    {
        fake_reply a("a", {});
        t.assert_true("no header, waits", !a.res->first_wait_over());
        a.request.closed = true;
        t.assert_true("no header, closed", a.res->first_wait_over());
    }
    {
        // the stop comes while the request is still checked: its session does not exist yet
        fake_reply a("a", conv("f3"), false);
        stop_call("f3");
        a.res->start_session();
        t.assert_true("an early stop counts", a.res->first_wait_over());
        t.assert_true("and leaves nothing behind", !is_listed("f3"));

        // a stop before the request came in is not meant for it
        fake_reply b("b", conv("f3"));
        t.assert_true("an older stop does not", !b.res->first_wait_over() && is_running("f3"));
    }
}

static void test_session_owner(testing & t) {
    server_unread_config() = {30000, true};
    {
        fake_reply a("a", conv("o1"));
        a.write();
        {
            fake_reply side("s", conv("o1"), false); // not streaming, or refused by its checks
            t.assert_true("a side request does not touch the reply", !a.res->should_stop());
            side.res->on_complete();
        }
        t.assert_true("nor when it is over", is_running("o1") && !a.res->should_stop());
    }
    {
        // replaced on purpose, and the older one ends after the newer one began
        auto a = std::make_unique<fake_reply>("a", conv("o2"));
        fake_reply b("b", conv("o2"));
        t.assert_true("the older one is stopped", a->res->first_wait_over());
        a->res->on_complete();
        a.reset();
        t.assert_true("the newer one is still listed", is_running("o2"));
        stop_call("o2");
        t.assert_true("and can be stopped", b.res->first_wait_over());
    }
    {
        // an error before the first piece leaves nothing behind
        fake_reply a("a", conv("o3"));
        a.res->on_complete();
        t.assert_true("nothing listed after an error", !is_listed("o3"));
    }
}

static void test_place_taken(testing & t) {
    server_unread_config() = {30000, true};
    fake_reply a("a", conv("p1"));
    a.write();
    fake_reply b("b", {}, false); // no header, not streaming

    fake_reply asks ("asks",  conv("p9", true));
    fake_reply quiet("quiet", conv("p8"));

    auto res = before_defer("asks", {"a", "b"});
    t.assert_true("both read: answered", res != nullptr);
    if (res) {
        const json body = res->to_json();
        t.assert_equal("task id", 7, res->id);
        t.assert_equal("status", 409, body["code"].get<int>());
        t.assert_equal("first", std::string("p1"), body["busy"][0]["conv_id"].get<std::string>());
        t.assert_true("second", body["busy"][1]["conv_id"].is_null());
        t.assert_equal("second id", std::string("b"), body["busy"][1]["id"].get<std::string>());
    }
    t.assert_true("the replies go on", !a.res->should_stop() && !b.res->should_stop());

    t.assert_true("without the header: waits",       before_defer("quiet", {"a", "b"})   == nullptr);
    t.assert_true("one place free: waits",           before_defer("asks",  {"a", ""})    == nullptr);
    t.assert_true("a place with other work: waits",  before_defer("asks",  {"a", "tts"}) == nullptr);

    server_unread_config().ask = false;
    t.assert_true("header ignored when off",         before_defer("asks",  {"a", "b"})   == nullptr);
    server_unread_config().ask = true;

    {
        // the next message of the chat that is being written: a stream replaces its reply, anything else does not
        fake_reply next("next", conv("p1", true), false);
        auto task = make_task("next");
        const auto places = []() {
            auto place = make_place(0, true, false);
            place.id = "a";
            return std::vector<server_place>{place};
        };
        task.params.stream = true;
        t.assert_true("same chat, streaming: waits",      server_stream_before_defer(task, 0, places) == nullptr);
        task.params.stream = false;
        t.assert_true("same chat, not streaming: asked",  server_stream_before_defer(task, 0, places) != nullptr);
    }

    // after a yes of the user: the stopped reply still holds its place for one step, there is no second question
    b.request.closed = true;
    t.assert_true("closed just now: waits",          before_defer("asks",  {"a", "b"})   == nullptr);
    t.assert_true("the other one is still asked for",before_defer("asks",  {"a"})        != nullptr);
    stop_call("p1");
    t.assert_true("stopped just now: waits",         before_defer("asks",  {"a"})        == nullptr);

    // nobody reads it: ended, no question
    fake_reply c("c", conv("p2"));
    c.write();
    c.leave_behind();
    t.assert_true("unread: waits",                   before_defer("asks",  {"c"})        == nullptr);
    t.assert_true("and the unread one ends",         wait_until([&]() { return c.finished.load(); }));
}

// one request with several prompts: every part is a task of its own, and all of them carry the id of the request
static void test_own_parts(testing & t) {
    server_unread_config() = {30000, true};
    {
        // the first part has the only place, the second one finds it taken
        fake_reply a("a", {{"X-Aidev-Ask", "1"}}, false);
        fake_reply b("b", {});
        t.assert_true("its own part is not asked about",    before_defer("a", {"a"})      == nullptr);
        t.assert_true("nor when another reply is read too", before_defer("a", {"a", "b"}) == nullptr);
        t.assert_true("a reply of another request is",      before_defer("a", {"b"})      != nullptr);
    }
    {
        fake_reply a("a", conv("s1", true));
        a.write();
        t.assert_true("the same for a stream with a session", before_defer("a", {"a"}) == nullptr && !a.res->should_stop());
    }
    for (const bool ask : { true, false }) {
        // the client is gone for a moment: a part that waits for the part before it is no other request
        server_unread_config() = {3600 * 1000, ask};
        const std::string id = ask ? "s2" : "s3";
        fake_reply a("a", conv(id));
        a.write();
        a.leave_behind();
        t.assert_true("its own part waits",               before_defer("a", {"a"}) == nullptr);
        sleep_ms(100);
        t.assert_true("and does not end the reply",       !a.finished && is_running(id));
        t.assert_true("another request waits",            before_defer("other", {"a"}) == nullptr);
        t.assert_true("and ends it",                      wait_until([&]() { return a.finished.load(); }));
    }
}

static void test_switched_off(testing & t) {
    server_unread_config() = {0, false};
    {
        fake_reply a("a", conv("z1"));
        a.write();
        a.leave_behind();
        sleep_ms(400);
        t.assert_true("goes on without a reader", !a.finished);
        t.assert_true("no answer",                before_defer("x", {"a"}) == nullptr);
        sleep_ms(100);
        t.assert_true("nor ended for a waiting request", !a.finished);
        stop_call("z1");
        t.assert_true("ends with a stop", wait_until([&]() { return a.finished.load(); }));
    }
    {
        // the session is the first step of every request with the header, and the first wait knows the connection only
        fake_reply a("a", conv("z2"), false);
        t.assert_true("listed at once", is_running("z2"));
        stop_call("z2");
        t.assert_true("a stop is not seen before the first result", !a.res->first_wait_over());
        t.assert_true("but after it", a.res->should_stop());
    }
    {
        fake_reply a("a", conv("z3"));
        fake_reply side("s", conv("z3"), false);
        t.assert_true("any request replaces the running reply", a.res->should_stop());
    }
    server_unread_config() = {0, true};
    {
        // only the question is on: an unread reply is not ended, and the request waits for it
        fake_reply a("a", conv("z4"));
        fake_reply asks("asks", {{"X-Aidev-Ask", "1"}});
        a.write();
        t.assert_true("read: asked", before_defer("asks", {"a"}) != nullptr);
        a.leave_behind();
        t.assert_true("unread: waits", before_defer("asks", {"a"}) == nullptr);
        sleep_ms(100);
        t.assert_true("and is not ended", !a.finished);
        stop_call("z4");
    }
}

int main(int argc, char ** argv) {
    testing t(std::cout);
    if (argc > 1) {
        t.set_filter(argv[1]);
    }

    t.test("switches",        test_switches);
    t.test("left",            test_left);
    t.test("to_end",          test_to_end);
    t.test("ask",             test_ask);
    t.test("readers",         test_readers);
    t.test("unread_ends",     test_unread_ends);
    t.test("waiting_request", test_waiting_request);
    t.test("first_wait",      test_first_wait);
    t.test("session_owner",   test_session_owner);
    t.test("place_taken",     test_place_taken);
    t.test("own_parts",       test_own_parts);
    t.test("switched_off",    test_switched_off);

    return t.summary();
}
