// aidevgenengine: --mtp-override-hf, the drafter-head file fetched by name from the -hf repository. The file
// name check and the decision are pure functions; the fetch itself runs end to end (real command line, real
// download and cache code) against a local http server that serves made-up repositories, so no network and no
// model is needed. The files are a few bytes and never loaded. Where it matters whether the file fits the model,
// they are tiny GGUF files, else plain text.
#include "testing.h"

#include "arg.h"
#include "common.h"
#include "download.h"
#include "http.h"
#include "mtp-override.h"

#include "ggml-cpp.h"
#include "ggml.h"
#include "gguf.h"
#include "json.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

const std::string COMMIT = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
const std::string MODEL  = "model-Q4_K_M.gguf";
const std::string HELPER = "mtphead-model-Q5_K.gguf"; // named like the published ones
const std::string DRAFT  = "mtp-model-Q4_K_M.gguf";   // what the engine takes for a draft model of its own

// repo id -> its files; the content of a file is "<repo>/<name>", or what g_contents has for that
std::map<std::string, std::vector<std::string>> g_repos;
std::map<std::string, std::string>              g_contents;

std::mutex                 g_mutex;
std::map<std::string, int> g_downloads;    // GET requests for a file, by its content
int                        g_requests = 0; // everything the server was asked
std::string                g_broken;       // the file with this content answers 500

std::filesystem::path g_cache_dir;
std::filesystem::path g_work_dir; // files made by a test, outside of the cache

int downloads(const std::string & repo, const std::string & file) {
    std::lock_guard<std::mutex> lock(g_mutex);
    return g_downloads[repo + "/" + file];
}

int requests() {
    std::lock_guard<std::mutex> lock(g_mutex);
    return g_requests;
}

void serve_repos(httplib::Server & server) {
    server.set_pre_routing_handler([](const httplib::Request &, httplib::Response &) {
        std::lock_guard<std::mutex> lock(g_mutex);
        g_requests++;
        return httplib::Server::HandlerResponse::Unhandled;
    });
    server.Get(R"(/api/models/(.+)/refs)", [](const httplib::Request & req, httplib::Response & res) {
        if (g_repos.count(req.matches[1]) == 0) {
            res.status = 404;
            return;
        }
        const auto branch = common_json{{"name", "main"}, {"targetCommit", COMMIT}};
        res.set_content(common_json{{"branches", common_json::array({ branch })}}.dump(), "application/json");
    });
    server.Get(R"(/api/models/(.+)/tree/.+)", [](const httplib::Request & req, httplib::Response & res) {
        auto files = common_json::array();
        unsigned long i = 0;
        for (const auto & name : g_repos[req.matches[1]]) {
            char oid[41];
            snprintf(oid, sizeof(oid), "%040lx", ++i);
            files.push_back({{"type", "file"}, {"path", name}, {"size", 1}, {"oid", oid}});
        }
        res.set_content(files.dump(), "application/json");
    });
    server.Get(R"(/(.+)/resolve/[0-9a-f]+/(.+))", [](const httplib::Request & req, httplib::Response & res) {
        const std::string content = req.matches[1].str() + "/" + req.matches[2].str();
        std::lock_guard<std::mutex> lock(g_mutex);
        if (content == g_broken) {
            res.status = 500;
            return;
        }
        if (req.method == "GET") {
            g_downloads[content]++;
        }
        const auto it = g_contents.find(content);
        res.set_content(it != g_contents.end() ? it->second : content, "application/octet-stream");
    });
}

std::string cached(std::string repo, const std::string & file) {
    string_replace_all(repo, "/", "--");
    return (g_cache_dir / ("models--" + repo) / "snapshots" / COMMIT / file).string();
}

std::string read_file(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    return { std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>() };
}

// what llama-server does with its command line up to the model load; throws where a start would stop
common_params start(std::vector<std::string> args) {
    args.insert(args.begin(), "llama-server");
    std::vector<char *> argv;
    for (auto & a : args) {
        argv.push_back(a.data());
    }
    common_params params;
    if (!common_params_parse((int) argv.size(), argv.data(), params, LLAMA_EXAMPLE_SERVER)) {
        throw std::runtime_error("the command line is refused");
    }
    common_models_handler handler;
    if (!params.model.hf_repo.empty()) {
        handler = common_models_handler_init(params, LLAMA_EXAMPLE_SERVER);
    }
    common_models_handler_apply(handler, params);
    return params;
}

void assert_not_used(testing & t, const common_params & params) {
    t.assert_equal("no override",             std::string(), params.mtp_override_path);
    t.assert_true ("no MTP block is loaded",  !params.load_mtp);
    t.assert_true ("nothing marked optional", !params.mtp_override_optional);
}

struct tensor_spec {
    std::string          name;
    ggml_type            type;
    std::vector<int64_t> ne;
};

// a GGUF file with 3 blocks, n_nextn of them MTP blocks; the published helpers have the keys of a model as well
std::string make_gguf(const std::vector<tensor_spec> & tensors, uint32_t n_nextn = 1, uint16_t n_parts = 1) {
    ggml_init_params params = {
        /*.mem_size   =*/ 1024*1024,
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ false,
    };
    ggml_context_ptr ctx  { ggml_init(params) };
    gguf_context_ptr gctx { gguf_init_empty() };

    gguf_set_val_str(gctx.get(), "general.architecture", "qwen4exp");
    gguf_set_val_u32(gctx.get(), "qwen4exp.block_count", 3);
    if (n_nextn > 0) {
        gguf_set_val_u32(gctx.get(), "qwen4exp.nextn_predict_layers", n_nextn);
    }
    if (n_parts > 1) {
        gguf_set_val_u16(gctx.get(), "split.count", n_parts);
    }
    for (const auto & s : tensors) {
        ggml_tensor * tensor = ggml_new_tensor(ctx.get(), s.type, (int) s.ne.size(), s.ne.data());
        ggml_set_name(tensor, s.name.c_str());
        std::memset(tensor->data, 0, ggml_nbytes(tensor));
        gguf_add_tensor(gctx.get(), tensor);
    }

    const std::string path = (g_work_dir / "make.gguf").string();
    if (!gguf_write_to_file(gctx.get(), path.c_str(), /* only_meta = */ false)) {
        throw std::runtime_error("failed to write '" + path + "'");
    }
    return read_file(path);
}

std::string write_file(const std::string & name, const std::string & content) {
    const std::string path = (g_work_dir / name).string();
    std::ofstream(path, std::ios::binary) << content;
    return path;
}

// block 0 and 1 are the trunk, block 2 is the MTP block
const std::vector<tensor_spec> TRUNK = {
    { "token_embd.weight",       GGML_TYPE_F32, { 8, 16 } },
    { "blk.0.attn_norm.weight",  GGML_TYPE_F32, { 8 } },
    { "blk.1.attn_norm.weight",  GGML_TYPE_F32, { 8 } },
};
const std::vector<tensor_spec> HEAD = {
    { "blk.2.attn_norm.weight",     GGML_TYPE_F32, { 8 } },
    { "blk.2.nextn.eh_proj.weight", GGML_TYPE_F32, { 16, 8 } },
};
const std::vector<tensor_spec> HEAD_OTHER_TYPE = {
    { "blk.2.attn_norm.weight",     GGML_TYPE_F32, { 8 } },
    { "blk.2.nextn.eh_proj.weight", GGML_TYPE_F16, { 16, 8 } },
};

std::vector<tensor_spec> operator+(std::vector<tensor_spec> a, const std::vector<tensor_spec> & b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}

void test_names(testing & t) {
    for (const char * name : { "mtphead-Qwen4-35B-A3B-Q5_K.gguf", "mtphead-Qwen4-35B-A3B_Q4_K.gguf", "a.gguf", "a.b.gguf" }) {
        t.assert_true(std::string("accepted: ") + name, aidev_mtp_hf_name_ok(name));
    }
    for (const char * name : { "", ".gguf", "a.bin", "a.gguf.exe", "a", "/a.gguf", "dir/a.gguf", "dir\\a.gguf", "C:a.gguf",
                               "../a.gguf", "..\\a.gguf", "a..gguf", "https://example.com/a.gguf" }) {
        t.assert_true(std::string("refused: '") + name + "'", !aidev_mtp_hf_name_ok(name));
    }
}

void test_decision(testing & t) {
    const std::string repo = "test/repo";
    auto check = [&](const char * what, const aidev_mtp_hf_decision & d, aidev_mtp_hf_action action) {
        t.assert_equal(what, (int) action, (int) d.action);
        t.assert_true(std::string(what) + ": a skip has a reason, nothing else has", d.reason.empty() == (action != AIDEV_MTP_HF_SKIP));
    };
    //                                                            file       --mtp-override  -hf   found  offline
    check("option not given",              aidev_mtp_hf_decide("",         "",             repo, false, false), AIDEV_MTP_HF_NONE);
    check("explicit path wins",            aidev_mtp_hf_decide(HELPER,     "/x/own.gguf",  repo, true,  false), AIDEV_MTP_HF_NONE);
    check("explicit path, no repository",  aidev_mtp_hf_decide(HELPER,     "/x/own.gguf",  "",   false, false), AIDEV_MTP_HF_NONE);
    check("explicit path, bad name",       aidev_mtp_hf_decide("../a.gguf", "/x/own.gguf", repo, false, false), AIDEV_MTP_HF_NONE);
    check("bad name",                      aidev_mtp_hf_decide("../a.gguf", "",            repo, true,  false), AIDEV_MTP_HF_SKIP);
    check("no repository",                 aidev_mtp_hf_decide(HELPER,     "",             "",   false, false), AIDEV_MTP_HF_SKIP);
    check("not in the repository",         aidev_mtp_hf_decide(HELPER,     "",             repo, false, false), AIDEV_MTP_HF_SKIP);
    check("in the repository",             aidev_mtp_hf_decide(HELPER,     "",             repo, true,  false), AIDEV_MTP_HF_USE);
    check("offline, not in the cache",     aidev_mtp_hf_decide(HELPER,     "",             repo, false, true),  AIDEV_MTP_HF_SKIP);
    check("offline, in the cache",         aidev_mtp_hf_decide(HELPER,     "",             repo, true,  true),  AIDEV_MTP_HF_USE);
}

void test_misfit(testing & t) {
    const std::string model = write_file("model.gguf", make_gguf(TRUNK + HEAD));

    auto fits = [&](const std::string & what, const std::string & model_path, const std::string & content) {
        t.assert_equal(what, std::string(), aidev_mtp_hf_misfit(model_path, write_file("helper.gguf", content)));
    };
    auto misfit = [&](const std::string & what, const std::string & model_path, const std::string & content, const std::string & reason) {
        const std::string actual = aidev_mtp_hf_misfit(model_path, write_file("helper.gguf", content));
        t.assert_true(what + ": '" + actual + "' has '" + reason + "'", actual.find(reason) != std::string::npos);
    };

    fits  ("the same tensors",          model, make_gguf(HEAD));
    fits  ("more tensors than needed",  model, make_gguf(TRUNK + HEAD));
    fits  ("another grouping",          model, make_gguf({ HEAD[0], { HEAD[1].name, GGML_TYPE_F32, { 128 } } }));
    misfit("a tensor is missing",       model, make_gguf({ HEAD[0] }),                                      "no tensor '" + HEAD[1].name + "'");
    misfit("another type",              model, make_gguf(HEAD_OTHER_TYPE),                                  "'" + HEAD[1].name + "' is f16");
    misfit("another size",              model, make_gguf({ HEAD[0], { HEAD[1].name, GGML_TYPE_F32, { 16, 4 } } }), "another size");
    misfit("not a GGUF file",           model, "some text",                                                 "not a readable GGUF file");
    const std::string whole = make_gguf(HEAD);
    misfit("cut short",                 model, whole.substr(0, whole.size() - 64),                          "incomplete");

    misfit("the model names an MTP block but has none", write_file("no-block.gguf", make_gguf(TRUNK)),            make_gguf(HEAD), "no MTP block");
    misfit("the model knows no MTP block",              write_file("no-nextn.gguf", make_gguf(TRUNK + HEAD, 0)), make_gguf(HEAD), "no MTP block");

    // a model in two parts, the MTP block is in the second one
    const std::string parts = write_file("parts-00001-of-00002.gguf", make_gguf(TRUNK, 1, 2));
    fits  ("the second part is not there", parts, make_gguf(HEAD_OTHER_TYPE)); // the model load reports it
    write_file("parts-00002-of-00002.gguf", make_gguf(HEAD, 1, 2));
    fits  ("a model in parts",               parts, make_gguf(HEAD));
    misfit("a model in parts, another type", parts, make_gguf(HEAD_OTHER_TYPE), "'" + HEAD[1].name + "' is f16");

    // the model load reports it
    fits  ("the model is not a GGUF file", write_file("text.gguf", "some text"), make_gguf(HEAD));
}

void test_fetch(testing & t) {
    const std::string repo = "test/fetch";
    g_repos[repo] = { MODEL, HELPER };

    auto check_used = [&](const common_params & params) {
        t.assert_equal("the model",             cached(repo, MODEL),  params.model.path);
        t.assert_equal("the override",          cached(repo, HELPER), params.mtp_override_path);
        t.assert_equal("the file is complete",  repo + "/" + HELPER,  read_file(params.mtp_override_path));
        t.assert_true ("the MTP block loads",   params.load_mtp);
        t.assert_true ("the start may go on without it", params.mtp_override_optional);
        t.assert_true ("it is no draft model",  params.speculative.draft.mparams.path.empty());
        t.assert_equal("it is fetched once",    1, downloads(repo, HELPER));
    };

    const std::vector<std::string> args = { "-hf", repo, "--hf-file", MODEL, "--spec-type", "draft-mtp", "--mtp-override-hf", HELPER };
    t.test("first start",  [&](testing &) { check_used(start(args)); });
    t.test("second start", [&](testing &) { check_used(start(args)); });
    t.test("--offline", [&](testing & t) {
        const int before = requests();
        auto offline = args;
        offline.push_back("--offline");
        check_used(start(offline));
        t.assert_equal("no request at all", before, requests());
    });
    t.test("no network", [&](testing &) {
        // nothing listens on port 1
        const std::string endpoint = common_get_env("MODEL_ENDPOINT");
        common_set_env("MODEL_ENDPOINT", "http://127.0.0.1:1/");
        const common_params params = start(args);
        common_set_env("MODEL_ENDPOINT", endpoint);
        check_used(params);
    });
    t.test("the option is not given", [&](testing & t) {
        const common_params params = start({ "-hf", repo, "--hf-file", MODEL });
        t.assert_equal("the model", cached(repo, MODEL), params.model.path);
        assert_not_used(t, params);
    });
}

void test_not_fetched(testing & t) {
    const std::string repo = "test/skip";
    g_repos[repo]         = { MODEL, HELPER };
    g_repos["test/plain"] = { MODEL };

    t.test("not in the repository", [&](testing & t) {
        const common_params params = start({ "-hf", "test/plain", "--mtp-override-hf", HELPER });
        t.assert_equal("the model", cached("test/plain", MODEL), params.model.path);
        assert_not_used(t, params);
    });
    t.test("the download fails", [&](testing & t) {
        g_broken = repo + "/" + HELPER;
        const common_params params = start({ "-hf", repo, "--mtp-override-hf", HELPER });
        g_broken.clear();
        t.assert_equal("the model", cached(repo, MODEL), params.model.path);
        assert_not_used(t, params);
    });
    t.test("--offline, only the model is in the cache", [&](testing & t) {
        const common_params params = start({ "-hf", repo, "--offline", "--mtp-override-hf", HELPER });
        t.assert_equal("the model", cached(repo, MODEL), params.model.path);
        assert_not_used(t, params);
    });
    t.test("not a plain file name", [&](testing & t) {
        const common_params params = start({ "-hf", repo, "--mtp-override-hf", "../" + HELPER });
        t.assert_equal("the model", cached(repo, MODEL), params.model.path);
        assert_not_used(t, params);
    });
    t.test("no -hf", [&](testing & t) {
        const common_params params = start({ "-m", "local.gguf", "--mtp-override-hf", HELPER });
        t.assert_equal("the model", std::string("local.gguf"), params.model.path);
        assert_not_used(t, params);
    });
    t.test("--mtp-override wins", [&](testing & t) {
        const common_params params = start({ "-hf", repo, "--mtp-override-hf", HELPER, "--mtp-override", "/x/own.gguf" });
        t.assert_equal("the given path", std::string("/x/own.gguf"), params.mtp_override_path);
        t.assert_true("a given path that does not fit still stops the start", !params.mtp_override_optional);
    });
    t.assert_equal("never fetched", 0, downloads(repo, HELPER));
}

// a repository that also ships a real draft model: used exactly when a start without the option uses it
void test_draft_model(testing & t) {
    const std::string repo = "test/draft";
    g_repos[repo] = { MODEL, HELPER, DRAFT };

    const std::vector<std::string> args = { "-hf", repo, "--spec-type", "draft-mtp" };
    auto with = [&](const std::string & file) {
        auto res = args;
        res.push_back("--mtp-override-hf");
        res.push_back(file);
        return start(res);
    };
    t.assert_equal("without the option",    cached(repo, DRAFT), start(args).speculative.draft.mparams.path);
    t.assert_equal("the file is not there", cached(repo, DRAFT), with("mtphead-other.gguf").speculative.draft.mparams.path);
    t.assert_equal("the file is used",      std::string(),       with(HELPER).speculative.draft.mparams.path);
}

// the file is fetched but does not fit the model: the params must be those of a start without the option
void test_does_not_fit(testing & t) {
    const std::string dflash = "dflash-model-Q4_K_M.gguf";

    auto add_repo = [](const std::string & repo, const std::string & model, const std::string & helper, const std::vector<std::string> & others) {
        g_repos[repo] = { MODEL, HELPER };
        g_repos[repo].insert(g_repos[repo].end(), others.begin(), others.end());
        g_contents[repo + "/" + MODEL]  = model;
        g_contents[repo + "/" + HELPER] = helper;
    };
    // draft: the file name of the draft model that is expected both times, "" for none
    auto check = [](testing & t, const std::string & repo, const std::vector<std::string> & more, const std::string & draft) {
        std::vector<std::string> args = { "-hf", repo };
        args.insert(args.end(), more.begin(), more.end());
        std::vector<std::string> with = args;
        with.push_back("--mtp-override-hf");
        with.push_back(HELPER);

        const std::string draft_path = draft.empty() ? "" : cached(repo, draft);
        const common_params params = start(with); // the first start of the repository: it has to fetch the draft model
        assert_not_used(t, params);
        t.assert_equal("the model",              cached(repo, MODEL), params.model.path);
        t.assert_equal("the draft model",        draft_path,          params.speculative.draft.mparams.path);
        t.assert_true ("the draft model is there", draft.empty() || std::filesystem::exists(draft_path));
        t.assert_equal("the file was fetched",   1,                   downloads(repo, HELPER));

        const common_params without = start(args);
        t.assert_equal("without the option: the model",       without.model.path,                     params.model.path);
        t.assert_equal("without the option: the draft model", without.speculative.draft.mparams.path, params.speculative.draft.mparams.path);
        t.assert_true ("without the option: the MTP block",   without.load_mtp == params.load_mtp);
        t.assert_true ("without the option: the types",       without.speculative.types == params.speculative.types);
    };

    const std::string model = make_gguf(TRUNK + HEAD);
    const std::string wrong = make_gguf(HEAD_OTHER_TYPE);

    t.test("the repository has a draft model", [&](testing & t) {
        add_repo("test/wrong", model, wrong, { DRAFT });
        check(t, "test/wrong", { "--spec-type", "draft-mtp" }, DRAFT);
        t.assert_equal("the draft model is fetched once", 1, downloads("test/wrong", DRAFT));
    });
    t.test("the same, --offline", [&](testing & t) {
        const int before = requests();
        check(t, "test/wrong", { "--spec-type", "draft-mtp", "--offline" }, DRAFT);
        t.assert_equal("no request at all", before, requests());
    });
    t.test("two kinds of draft models", [&](testing & t) {
        add_repo("test/wrong-two", model, wrong, { dflash, DRAFT });
        check(t, "test/wrong-two", { "--spec-type", "draft-mtp,draft-dflash" }, DRAFT);
    });
    t.test("no draft model", [&](testing & t) {
        add_repo("test/wrong-none", model, wrong, {});
        check(t, "test/wrong-none", { "--spec-type", "draft-mtp" }, "");
    });
    t.test("no draft model is asked for", [&](testing & t) {
        add_repo("test/wrong-plain", model, wrong, { DRAFT });
        check(t, "test/wrong-plain", {}, "");
        t.assert_equal("the draft model is not fetched", 0, downloads("test/wrong-plain", DRAFT));
    });
    // its MTP block comes as a draft model: with the option this start built an MTP context without tensors
    t.test("the model has no MTP block", [&](testing & t) {
        add_repo("test/no-block", make_gguf(TRUNK), make_gguf(HEAD), { DRAFT });
        check(t, "test/no-block", { "--spec-type", "draft-mtp" }, DRAFT);
    });
    t.test("a file that fits", [&](testing & t) {
        add_repo("test/right", model, make_gguf(HEAD), { DRAFT });
        const common_params params = start({ "-hf", "test/right", "--spec-type", "draft-mtp", "--mtp-override-hf", HELPER });
        t.assert_equal("the override",                   cached("test/right", HELPER), params.mtp_override_path);
        t.assert_true ("the MTP block loads",            params.load_mtp);
        t.assert_true ("the start may go on without it", params.mtp_override_optional);
        t.assert_equal("no draft model",                 std::string(), params.speculative.draft.mparams.path);
        t.assert_equal("the draft model is not fetched", 0, downloads("test/right", DRAFT));
    });
}

// a file whose name looks like a draft model of the repository is still never loaded as one
void test_named_like_a_draft(testing & t) {
    const std::string named = "mtp-head-Q4_K_M.gguf";

    auto add_repo = [&](const std::string & repo, const std::vector<tensor_spec> & helper, const std::vector<std::string> & files) {
        g_repos[repo] = files;
        g_contents[repo + "/" + MODEL] = make_gguf(TRUNK + HEAD);
        g_contents[repo + "/" + named] = make_gguf(helper);
    };
    auto start_with = [&](const std::string & repo, const std::vector<std::string> & more) {
        std::vector<std::string> args = { "-hf", repo, "--spec-type", "draft-mtp", "--mtp-override-hf", named };
        args.insert(args.end(), more.begin(), more.end());
        return start(args);
    };

    t.test("the download fails", [&](testing & t) {
        add_repo("test/named-broken", HEAD, { MODEL, named });
        g_broken = "test/named-broken/" + named;
        const common_params params = start_with("test/named-broken", {});
        g_broken.clear();
        assert_not_used(t, params);
        t.assert_equal("the model",      cached("test/named-broken", MODEL), params.model.path);
        t.assert_equal("no draft model", std::string(), params.speculative.draft.mparams.path);
    });
    t.test("it does not fit", [&](testing & t) {
        add_repo("test/named-wrong", HEAD_OTHER_TYPE, { MODEL, named });
        const common_params params = start_with("test/named-wrong", {});
        assert_not_used(t, params);
        t.assert_equal("no draft model", std::string(), params.speculative.draft.mparams.path);
    });
    t.test("it does not fit, there is a real draft model", [&](testing & t) {
        add_repo("test/named-both", HEAD_OTHER_TYPE, { MODEL, named, DRAFT });
        const common_params params = start_with("test/named-both", {});
        assert_not_used(t, params);
        t.assert_equal("the draft model", cached("test/named-both", DRAFT), params.speculative.draft.mparams.path);
    });
    t.test("it fits", [&](testing & t) {
        add_repo("test/named-right", HEAD, { MODEL, named, DRAFT });
        const common_params params = start_with("test/named-right", {});
        t.assert_equal("the override",   cached("test/named-right", named), params.mtp_override_path);
        t.assert_equal("no draft model", std::string(), params.speculative.draft.mparams.path);
    });
    t.test("the draft model is asked for with -hfd", [&](testing & t) {
        add_repo("test/named-hfd",   HEAD, { MODEL, named, DRAFT });
        add_repo("test/named-other", HEAD, { MODEL, named });
        t.assert_equal("from the same repository", cached("test/named-hfd", DRAFT),
                       start_with("test/named-hfd", { "-hfd", "test/named-hfd" }).speculative.draft.mparams.path);
        t.assert_equal("from another one, where the name is another file", cached("test/named-other", named),
                       start_with("test/named-hfd", { "-hfd", "test/named-other" }).speculative.draft.mparams.path);
    });
}

// a repository of presets starts the router: the option is for the models it starts, not for itself
void test_preset_repo(testing & t) {
    g_repos["test/preset"] = { "preset.ini", MODEL, HELPER };
    const common_params params = start({ "-hf", "test/preset", "--mtp-override-hf", HELPER });
    t.assert_equal("the presets", cached("test/preset", "preset.ini"), params.models_preset);
    assert_not_used(t, params);
    t.assert_equal("never fetched", 0, downloads("test/preset", HELPER));
}

} // namespace

int main(int argc, char ** argv) {
    testing t;

    const char * verbose = getenv("LLAMA_TEST_VERBOSE");
    if (verbose) {
        t.verbose = std::string(verbose) == "1";
    }
    if (argc > 1) {
        t.set_filter(argv[1]);
    }

    httplib::Server server;
    serve_repos(server);
    const int port = server.bind_to_any_port("127.0.0.1");

    // the location of the cache is read once, so it is set before anything else
    g_cache_dir = std::filesystem::temp_directory_path() / ("test-mtp-override-hf-" + std::to_string(port));
    g_work_dir  = std::filesystem::temp_directory_path() / ("test-mtp-override-hf-files-" + std::to_string(port));
    std::filesystem::remove_all(g_cache_dir);
    std::filesystem::create_directories(g_work_dir);
    common_set_env("LLAMA_CACHE", g_cache_dir.string());
    common_set_env("MODEL_ENDPOINT", "http://127.0.0.1:" + std::to_string(port) + "/");

    std::thread server_thread([&server] { server.listen_after_bind(); });
    server.wait_until_ready();

    t.test("names",       test_names);
    t.test("decision",    test_decision);
    t.test("misfit",      test_misfit);
    t.test("fetch",       test_fetch);
    t.test("not fetched", test_not_fetched);
    t.test("draft model", test_draft_model);
    t.test("does not fit", test_does_not_fit);
    t.test("named like a draft", test_named_like_a_draft);
    t.test("preset repo", test_preset_repo);

    server.stop();
    server_thread.join();
    std::filesystem::remove_all(g_cache_dir);
    std::filesystem::remove_all(g_work_dir);

    return t.summary();
}
