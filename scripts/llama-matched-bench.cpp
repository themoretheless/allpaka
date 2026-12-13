// Matched teacher-forced workload for shared_activation_bench ... forced.
// Link against the installed llama/ggml libraries; no sampling or tokenization.
#include <llama.h>
#include <ggml-backend.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

// Diagnostic only: observing nodes splits the graph and inhibits fusion.
// These synchronized wall spans locate expensive operations, not production
// GPU kernel durations. Leave LLAMA_MATCHED_PROFILE unset for throughput.
struct Profile {
    bool measured = false;
    std::string phase;
    std::chrono::steady_clock::time_point start;
    std::map<std::string, std::pair<int, double>> spans;
};
static bool observe(ggml_tensor * t, bool ask, void * data) {
    auto & p = *static_cast<Profile *>(data);
    if (ask) {
        if (!p.measured || p.phase == "seed" || t->op == GGML_OP_NONE || t->op == GGML_OP_VIEW ||
            t->op == GGML_OP_RESHAPE || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE) return false;
        p.start = std::chrono::steady_clock::now();
    } else {
        // Strip the layer suffix to accumulate the same operation across layers.
        std::string name = ggml_get_name(t);
        auto suffix = name.find_last_of('-');
        if (suffix != std::string::npos) name.resize(suffix);
        auto & span = p.spans[p.phase + ":" + ggml_op_name(t->op) + ":" + name];
        ++span.first;
        span.second += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - p.start).count();
    }
    return true;
}

static void check(bool ok, const char * message) {
    if (!ok) throw std::runtime_error(message);
}
static constexpr int32_t ubatch_size = 512;
static void decode(llama_context * ctx, std::vector<llama_token> & tokens) {
    check(llama_decode(ctx, llama_batch_get_one(tokens.data(), (int32_t) tokens.size())) == 0, "llama_decode failed");
    llama_synchronize(ctx);
}
static std::vector<float> logits(llama_context * ctx, int n) {
    auto p = llama_get_logits_ith(ctx, -1);
    check(p != nullptr, "missing logits");
    std::vector<float> out(p, p + n);
    check(std::all_of(out.begin(), out.end(), [](float x) { return std::isfinite(x); }), "nonfinite logits");
    return out;
}
template<class T> static void array(const std::vector<T> & v) {
    std::cout << '[';
    for (size_t i = 0; i < v.size(); ++i) { if (i) std::cout << ','; std::cout << v[i]; }
    std::cout << ']';
}
// The controller releases one warmed engine at a time. Never include a
// pipe read, log write or the other engine's work in a timed interval.
static void wait_for_round(int64_t round) {
    std::cout << "READY " << round << std::endl;
    std::string request;
    check(std::getline(std::cin, request) && request == std::to_string(round), "invalid round request");
}
int main(int argc, char ** argv) try {
    const bool cpu = argc > 4 && std::string(argv[argc-1]) == "--cpu";
    if (cpu) --argc;
    const bool paced = argc == 6 && std::string(argv[4]) == "--paced";
    const std::string mode = argc >= 5 ? argv[paced ? 5 : 4] : "forced";
    const bool replay = mode == "replay";
    const bool from_prompt = replay || mode == "forced-prompt";
    check((argc == 4 || argc == 5 || paced) && (from_prompt || mode == "forced"),
          "MODEL PP ROUNDS [--paced] [forced|forced-prompt|replay] [--cpu]");
    int pp = std::stoi(argv[2]), rounds = std::stoi(argv[3]);
    check(pp > 0 && pp <= 32768 && rounds > 0, "PP must be 1..32768, ROUNDS > 0");
    ggml_backend_load_all();
    llama_backend_init();
    // Allpaka uses the system Metal device or CUDA ordinal 0. Restrict
    // llama.cpp to the same accelerator, including on multi-GPU hosts.
    ggml_backend_dev_t devices[] = {nullptr, nullptr};
    const char * backend = "cpu";
    int threads = 16;
    if (cpu) {
        const char * limit = std::getenv("ALLPAKA_CPU_THREADS");
        check(limit != nullptr && (threads = std::stoi(limit)) > 0, "missing CPU thread limit");
    } else {
#ifdef __APPLE__
        backend = "metal";
        devices[0] = ggml_backend_dev_by_name("MTL0");
        if (!devices[0]) devices[0] = ggml_backend_dev_by_name("Metal");
#else
        backend = "cuda";
        devices[0] = ggml_backend_dev_by_name("CUDA0");
#endif
        check(devices[0] != nullptr, "expected Metal or CUDA device 0");
    }
    auto mp = llama_model_default_params();
    mp.devices = devices;
    mp.n_gpu_layers = cpu ? 0 : std::numeric_limits<int32_t>::max();
    mp.split_mode = LLAMA_SPLIT_MODE_NONE;
    mp.main_gpu = 0;
    auto model = llama_model_load_from_file(argv[1], mp); check(model, "model load failed");
    auto cp = llama_context_default_params();
    // Let llama.cpp split the prompt internally and project only the final token.
    cp.n_ctx = pp + 33; cp.n_batch = std::max(pp, ubatch_size); cp.n_ubatch = ubatch_size;
    cp.n_threads = threads; cp.n_threads_batch = threads;
    if (cpu) {
        cp.offload_kqv = false;
        cp.op_offload = false;
    }
    cp.type_k = GGML_TYPE_F16; cp.type_v = GGML_TYPE_F16;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    Profile profile;
    if (std::getenv("LLAMA_MATCHED_PROFILE")) { cp.cb_eval = observe; cp.cb_eval_user_data = &profile; }
    auto ctx = llama_init_from_model(model, cp); check(ctx, "context creation failed");
    if (cpu) check(llama_n_threads(ctx) == threads && llama_n_threads_batch(ctx) == threads,
                   "llama.cpp changed the CPU thread count");
    int vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    auto token = [vocab](int i) { return (llama_token)(((i + 32) * 733 + 17) % std::min(vocab, 30000)); };
    std::vector<llama_token> prompt(pp), inputs(32), one(1, 1);
    if (replay) {
        std::istringstream line;
        if (paced) {
            std::cout << "READY input" << std::endl;
            std::string ids;
            check(bool(std::getline(std::cin, ids)), "missing token stream");
            line.str(ids);
        }
        std::istream & source = paced ? line : std::cin;
        for (auto * sequence : {&prompt, &inputs}) {
            for (auto & id : *sequence)
                check((source >> id) && id >= 0 && id < vocab, "invalid or missing replay token");
        }
        std::string extra;
        check(!(source >> extra), "unexpected extra replay tokens");
    } else {
        for (int i = 0; i < pp; ++i) prompt[i] = token(i);
        for (int i = 0; i < 32; ++i) inputs[i] = token((from_prompt ? pp : 0) + i);
    }
    std::vector<double> prefill, generation;
    std::vector<float> prefill_logits, decode_logits;
    std::vector<int> warmup_argmax;
    auto checkpoint = [&]() {
        auto values = logits(ctx, vocab);
        warmup_argmax.push_back(int(std::max_element(values.begin(), values.end()) - values.begin()));
    };
    using clock = std::chrono::steady_clock;
    for (int64_t r = 0; r <= rounds; ++r) {
        if (paced) wait_for_round(r);
        profile.measured = r > 0; profile.phase = "prefill";
        llama_memory_clear(llama_get_memory(ctx), true);
        auto t = clock::now(); decode(ctx, prompt);
        double sec = std::chrono::duration<double>(clock::now() - t).count();
        if (r) prefill.push_back(pp / sec);
        prefill_logits = logits(ctx, vocab);
        if (!from_prompt) {
            llama_memory_clear(llama_get_memory(ctx), true);
            profile.phase = "seed";
            one[0] = 1; decode(ctx, one);
        }
        profile.phase = "decode";
        t = clock::now();
        if (!r) checkpoint();
        for (auto input : inputs) {
            one[0] = input; decode(ctx, one);
            if (!r) checkpoint();
        }
        sec = std::chrono::duration<double>(clock::now() - t).count();
        if (r) generation.push_back(32 / sec);
        decode_logits = logits(ctx, vocab);
    }
    if (paced) wait_for_round(int64_t(rounds) + 1);
    std::cout << std::setprecision(std::numeric_limits<double>::max_digits10)
        << "{\"pp\":" << pp << ",\"rounds\":" << rounds
        << ",\"backend\":" << std::quoted(backend)
        << ",\"device\":" << std::quoted(cpu ? "host CPU" : ggml_backend_dev_description(devices[0]))
        << ",\"cpu_threads\":" << (cpu ? std::to_string(threads) : "null")
        << ",\"warmup_rounds\":1,\"decode_context_tokens\":" << (from_prompt ? pp : 1) << ",\"decode_tokens\":32"
        << ",\"decode_kind\":\"forced_full_logits\",\"kv_format\":\"f16\""
        << ",\"prefill_chunk\":" << ubatch_size << ",\"gpu_offload\":" << (!cpu && llama_supports_gpu_offload() ? "true" : "false")
        << ",\"decode_seed\":" << (from_prompt ? "null" : "1") << ",\"prefill_inputs\":";
    array(prompt); std::cout << ",\"prefill_tokens_per_second\":";
    array(prefill); std::cout << ",\"decode_tokens_per_second\":"; array(generation);
    std::cout << ",\"forced_decode_inputs\":"; array(inputs);
    std::cout << ",\"warmup_argmax\":"; array(warmup_argmax);
    std::cout << ",\"prefill_logits\":"; array(prefill_logits);
    std::cout << ",\"decode_final_logits\":"; array(decode_logits);
    std::cout << ",\"profile\":[";
    bool first = true;
    for (const auto & span : profile.spans) {
        if (!first) std::cout << ','; first = false;
        std::cout << "{\"op\":\"" << span.first << "\",\"calls\":" << span.second.first
            << ",\"synchronized_wall_ms\":" << span.second.second << '}';
    }
    std::cout << ']';
    std::cout << "}\n";
    llama_free(ctx); llama_model_free(model); llama_backend_free();
    return 0;
} catch (const std::exception & e) { std::cerr << e.what() << '\n'; return 1; }
