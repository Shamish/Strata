#include "strata/gigachat4/model.hpp"
#include "strata/gigachat4/session.cuh"

#include <array>
#include <charconv>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <string_view>

namespace {

using Clock = std::chrono::steady_clock;

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

struct Stream {
    cudaStream_t handle;
    Stream() { check(cudaStreamCreateWithFlags(&handle, cudaStreamNonBlocking)); }
    ~Stream() { cudaStreamDestroy(handle); }
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;
};

int number(std::string_view s) {
    int value;
    auto [end, error] = std::from_chars(s.data(), s.data() + s.size(), value);
    if (error != std::errc{} || end != s.data() + s.size()) throw std::runtime_error("Invalid integer");
    return value;
}

std::vector<int> token_file(const char* path) {
    std::ifstream input(path);
    if (!input) throw std::runtime_error("Cannot open token file");
    std::vector<int> tokens;
    for (std::string token; input >> token;) tokens.push_back(number(token));
    return tokens;
}

void compare(const std::vector<float>& logits, const std::filesystem::path& path, int step) {
    std::vector<float> expected(logits.size());
    std::ifstream file(path, std::ios::binary);
    const auto n = logits.size() * sizeof(float);
    if (!file.read(reinterpret_cast<char*>(expected.data()), n) || file.peek() != EOF)
        throw std::runtime_error("Cannot read reference logits: " + path.string());
    double sq = 0, ref_power = 0, cross = 0, actual_power = 0;
    for (size_t i = 0; i < logits.size(); ++i) {
        const double a = logits[i], b = expected[i];
        if (!std::isfinite(a) || !std::isfinite(b)) throw std::runtime_error("Non-finite logit");
        sq += (a - b) * (a - b);
        ref_power += b * b;
        cross += a * b;
        actual_power += a * a;
    }
    const auto best = [](const std::vector<float>& v) { return std::max_element(v.begin(), v.end()) - v.begin(); };
    const auto a = best(logits), b = best(expected);
    const double error = std::sqrt(sq / ref_power), cosine = cross / std::sqrt(ref_power * actual_power);
    std::cout << "step=" << step << " nrmse=" << error << " cosine=" << cosine
              << " top=" << a << " reference_top=" << b << std::endl;
    if (error > 0.2 || a != b) throw std::runtime_error("Native logits differ from the llama.cpp reference");
}

}  // namespace

int main(int argc, char** argv) {
    if ((argc != 5 && argc != 6) || (argc == 6 && std::string_view(argv[5]) != "--mtp-3")) {
        std::cerr << "usage: strata-gigachat4-generate MODEL.gguf CONTEXT TOKEN_FILE NEW_TOKENS [--mtp-3]\n"
                     "       strata-gigachat4-generate MODEL.gguf CONTEXT --oracle LLAMA_REFERENCE_DIR\n";
        return 2;
    }
    try {
        const strata::GgufFile f(argv[1]);
        const auto layout = strata::gigachat4::load_layout(f);
        const auto context = number(argv[2]);
        const bool oracle = std::string_view(argv[3]) == "--oracle";
        const bool mtp = argc == 6;
        const char* setting = std::getenv("STRATA_GIGACHAT_PREFILL_ROWS");
        const int batch = setting ? number(setting) : strata::gigachat4::default_prefill_rows;
        if (batch < 1 || batch > strata::gigachat4::max_prefill_rows)
            throw std::runtime_error("STRATA_GIGACHAT_PREFILL_ROWS is out of range");
        if (oracle && mtp) throw std::runtime_error("Use the separate MTP oracle check for draft logits");
        const auto prompt = oracle ? std::vector<int>{345, 1219, 72, 922} : token_file(argv[3]);
        const auto new_tokens = oracle ? 0 : number(argv[4]);
        if (context <= 0 || new_tokens < 0 || prompt.empty() ||
            prompt.size() + size_t(new_tokens > 0 ? new_tokens - 1 : 0) > size_t(context))
            throw std::runtime_error("Invalid token count or context");
        Stream stream;
        std::vector<float> logits(layout.vocabulary);
        const auto start = Clock::now();
        strata::gigachat4::CudaSession session(f, context, stream.handle, mtp, batch);
        check(cudaStreamSynchronize(stream.handle));
        size_t free_bytes, total_bytes;
        check(cudaMemGetInfo(&free_bytes, &total_bytes));
        std::cerr << "ready seconds=" << std::chrono::duration<double>(Clock::now() - start).count()
                  << " free_MiB=" << free_bytes / (1024 * 1024) << " prefill_rows=" << batch << std::endl;
        if (oracle) {
            for (size_t i = 0; i < prompt.size(); ++i) {
                session.decode(prompt[i]);
                session.copy_logits(logits);
                if (session.greedy_token() != std::max_element(logits.begin(), logits.end()) - logits.begin())
                    throw std::runtime_error("GPU greedy reduction disagrees with host");
                compare(logits, std::filesystem::path(argv[4]) / (std::to_string(i) + "-result_output.f32"), i);
            }
        } else {
            const auto prefill_start = Clock::now();
            constexpr size_t progress_interval = 8192;
            const size_t chunk_size = prompt.size() >= 32768 ? progress_interval : prompt.size();
            int token = 0;
            const std::span<const int> input(prompt);
            for (size_t offset = 0; offset < input.size(); offset += chunk_size) {
                const size_t count = std::min(chunk_size, input.size() - offset);
                const auto chunk = input.subspan(offset, count);
                if (offset + count == input.size()) {
                    session.prefill(chunk);
                    token = session.greedy_token();
                } else {
                    session.prefill_context(chunk);
                    check(cudaStreamSynchronize(stream.handle));
                }
                if (chunk_size < input.size()) {
                    const auto elapsed = std::chrono::duration<double>(Clock::now() - prefill_start).count();
                    std::cerr << "prefill_progress=" << offset + count << '/' << input.size()
                              << " seconds=" << elapsed << std::endl;
                }
            }
            const auto prefill_end = Clock::now();
            std::vector<int> output;
            int draft_proposed = 0, draft_accepted = 0;
            while (output.size() < size_t(new_tokens)) {
                const int remaining = new_tokens - output.size();
                if (mtp && remaining > 1) {
                    const auto round = session.speculate(token, std::min(4, remaining - 1));
                    output.insert(output.end(), round.tokens.begin(), round.tokens.begin() + round.accepted);
                    token = round.next;
                    draft_proposed += round.proposed;
                    draft_accepted += round.accepted - 1;
                } else {
                    output.push_back(token);
                    if (remaining > 1) {
                        session.decode(token);
                        token = session.greedy_token();
                    }
                }
            }
            const auto decode_end = Clock::now();
            for (int token : output) std::cout << token << '\n';
            const auto pp = std::chrono::duration<double>(prefill_end - prefill_start).count();
            const auto tg = std::chrono::duration<double>(decode_end - prefill_end).count();
            std::cerr << "prompt_tokens=" << prompt.size() << " prefill_tps=" << prompt.size() / pp
                      << " generated_tokens=" << output.size() << " decode_tps="
                      << (new_tokens > 1 ? (new_tokens - 1) / tg : 0.0);
            if (mtp) std::cerr << " draft_proposed=" << draft_proposed << " draft_accepted=" << draft_accepted;
            std::cerr << '\n';
        }
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
