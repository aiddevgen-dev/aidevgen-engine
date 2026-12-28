#include "testing.h"

#include "../tools/server/server-common.h"
#include "../tools/server/server-schema.h"
#include "../tools/server/server-task.h"

#include <string>

// aidevgenengine (v1.2.6): a reply without guessed words (request field aidev_no_guess). no model needed.
// what needs a model is not tested here. it was compared once by hand, with a tiny model of random numbers on a
// processor: a reply with the field has no draft_n in its timings, and the next request of the same chat, with guesses,
// tries and keeps the same words as after a reply with guesses, and as a fresh engine that reads the whole chat

static task_params read_request(const json & data) {
    static const common_params params_base = common_params();
    return server_schema::eval_llama_cmpl_schema(nullptr, params_base, {}, data);
}

static bool is_refused(const json & data) {
    try {
        read_request(data);
    } catch (const std::exception &) {
        return true;
    }
    return false;
}

static void test_field(testing & t) {
    t.assert_true("off without the field", !read_request(json::object()).no_guess);
    t.assert_true("off with other fields", !read_request({{"cache_prompt", true}, {"stream", true}}).no_guess);
    t.assert_true("null is no value",      !read_request({{"aidev_no_guess", nullptr}}).no_guess);
    t.assert_true("false",                 !read_request({{"aidev_no_guess", false}}).no_guess);
    t.assert_true("true",                   read_request({{"aidev_no_guess", true}}).no_guess);

    // as the other switches of a request, not silently the wrong one of the two
    t.assert_true("a word is refused",         is_refused({{"aidev_no_guess", "yes"}}));
    t.assert_true("so it is for cache_prompt", is_refused({{"cache_prompt", "yes"}}));
}

// an app that reads generation_settings finds what it found in v1.2.5
static void test_settings(testing & t) {
    const json without = read_request(json::object()).to_json();
    const json with    = read_request({{"aidev_no_guess", true}}).to_json();
    t.assert_true("not told",      !with.contains("aidev_no_guess"));
    t.assert_true("same settings", with == without);
}

// the numbers of a reply without guesses are those of an engine without guessing: no draft_n at all
static void test_timings(testing & t) {
    server_slot_stats stats;
    stats.n_gen = 10;
    t.assert_true("nothing guessed: no draft_n",          !stats.to_json().contains("draft_n"));
    t.assert_true("nothing guessed: no draft_n_accepted", !stats.to_json().contains("draft_n_accepted"));
    stats.n_draft_tokens   = 6;
    stats.n_draft_accepted = 4;
    t.assert_equal("guessed", 6, stats.to_json().at("draft_n").get<int>());
    t.assert_equal("kept",    4, stats.to_json().at("draft_n_accepted").get<int>());
}

int main(int argc, char ** argv) {
    testing t(std::cout);
    if (argc > 1) {
        t.set_filter(argv[1]);
    }

    t.test("field",    test_field);
    t.test("settings", test_settings);
    t.test("timings",  test_timings);

    return t.summary();
}
