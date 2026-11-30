#include "strata/gigachat4/session.cuh"
#include "strata/gigachat4/model.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <iostream>
#include <span>
#include <sstream>
#include <stop_token>
#include <string>
#include <thread>
#include <vector>

namespace {
using strata::gigachat4::CudaSession;
using Clock = std::chrono::steady_clock;

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

struct Stream {
    cudaStream_t handle{};
    Stream() { check(cudaStreamCreateWithFlags(&handle, cudaStreamNonBlocking)); }
    ~Stream() { cudaStreamDestroy(handle); }
};

int integer(std::string_view value) {
    int result;
    const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), result);
    if (error != std::errc{} || end != value.data() + value.size())
        throw std::invalid_argument("Invalid GigaChat4 integer");
    return result;
}

std::vector<int> parse_ids(std::string_view field, int context, uint64_t vocabulary) {
    if (field.empty()) throw std::invalid_argument("Prompt is empty");
    std::vector<int> ids;
    for (;;) {
        const auto comma = field.find(',');
        if (ids.size() == static_cast<size_t>(context))
            throw std::invalid_argument("Prompt exceeds context");
        const int id = integer(field.substr(0, comma));
        if (id < 0 || static_cast<uint64_t>(id) >= vocabulary)
            throw std::invalid_argument("GigaChat4 token ID is out of range");
        ids.push_back(id);
        if (comma == std::string_view::npos) return ids;
        field.remove_prefix(comma + 1);
    }
}

double milliseconds(Clock::time_point begin) {
    return std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
}

void generate(CudaSession& session, cudaStream_t stream, std::stop_token stop,
              const std::string& line, int context, int eos, uint64_t vocabulary) {
    std::istringstream command(line);
    std::string word, field;
    command >> word;
    if (!(command >> field)) throw std::invalid_argument("Missing generation limit");
    const int limit = integer(field);
    std::string ids_field;
    while (command >> field) {
        if (field == "prefill=1" || field == "ckpt=0" || field.starts_with("seed=")) continue;
        if (field.find('=') != std::string::npos)
            throw std::invalid_argument("GigaChat4 currently supports greedy text inference only");
        if (!ids_field.empty()) throw std::invalid_argument("Unexpected GEN argument");
        ids_field = field;
    }
    const auto ids = parse_ids(ids_field, context, vocabulary);
    if (limit < 0 || limit > context - static_cast<int>(ids.size()))
        throw std::invalid_argument("Prompt plus generation exceeds context");

    session.reset();
    const auto start = Clock::now();
    std::span<const int> input(ids);
    for (size_t offset = 0; offset < ids.size() && !stop.stop_requested();) {
        const auto count = std::min<size_t>(2048, ids.size() - offset);
        const auto chunk = input.subspan(offset, count);
        if (limit > 0 && offset + count == ids.size()) session.prefill(chunk);
        else session.prefill_context(chunk);
        check(cudaStreamSynchronize(stream));
        offset += count;
        const double elapsed = milliseconds(start);
        std::cout << "PP " << offset << ' ' << ids.size() << ' ' << elapsed << ' '
                  << (elapsed > 0 ? offset * 1000.0 / elapsed : 0) << std::endl;
    }
    const double prompt_ms = milliseconds(start);
    const auto infer = Clock::now();
    int made = 0, offered = 0, accepted = 0;
    bool eos_seen = false;
    if (limit > 0 && !stop.stop_requested()) {
        int token = session.greedy_token();
        const auto deliver = [&](int id) {
            if (id == eos) {
                eos_seen = true;
                return;
            }
            std::cout << "T " << id << std::endl;
            ++made;
        };
        while (made < limit && !stop.stop_requested() && !eos_seen) {
            const int left = limit - made;
            if (left >= 3 && token != eos) {
                const auto round = session.speculate(token, std::min(4, left - 1));
                offered += round.proposed;
                accepted += round.accepted - 1;
                for (int i = 0; i < round.accepted && !eos_seen && !stop.stop_requested(); ++i)
                    deliver(round.tokens[i]);
                token = round.next;
            } else {
                deliver(token);
                if (made < limit && !stop.stop_requested() && !eos_seen) {
                    session.decode(token);
                    token = session.greedy_token();
                }
            }
        }
    }
    check(cudaStreamSynchronize(stream));
    const char* finish = stop.stop_requested() ? "cancel" : (eos_seen ? "stop" : "length");
    std::cout << "DONE " << made << ' ' << input.size() << ' ' << prompt_ms << ' '
              << milliseconds(infer) << ' ' << finish
              << ' ' << accepted << ' ' << offered << " 0" << std::endl;
}
}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 8 || std::string_view(argv[1]) != "--serve" ||
            std::string_view(argv[2]) != "--model" || std::string_view(argv[4]) != "--max-context" ||
            std::string_view(argv[6]) != "--chunk")
            throw std::invalid_argument("Usage: strata-gigachat4 --serve --model GGUF --max-context N --chunk N");
        const int context = integer(argv[5]), batch = integer(argv[7]);
        const strata::GgufFile model(argv[3]);
        const auto* eos = model.get("tokenizer.ggml.eos_token_id");
        if (!eos || eos->type != strata::MetaType::U32)
            throw std::invalid_argument("GGUF EOS token missing");
        const auto vocabulary = strata::gigachat4::load_layout(model).vocabulary;
        Stream stream;
        CudaSession session(model, context, stream.handle, true, batch);
        check(cudaStreamSynchronize(stream.handle));
        std::cout << "READY " << context << " stop" << std::endl;
        std::jthread worker;
        for (std::string line; std::getline(std::cin, line);) {
            if (line == "QUIT") break;
            if (line == "STOP") {
                worker.request_stop();
                continue;
            }
            if (worker.joinable()) worker.join();
            if (!line.starts_with("GEN ")) {
                std::cout << "ERR Unsupported GigaChat4 engine command" << std::endl;
                continue;
            }
            worker = std::jthread([&, command = std::move(line)](std::stop_token stop) {
                try {
                    generate(session, stream.handle, stop, command, context, static_cast<int>(eos->u), vocabulary);
                } catch (const std::invalid_argument& e) {
                    std::cout << "ERR " << e.what() << std::endl;
                } catch (const std::exception& e) {
                    std::cerr << "GigaChat4: " << e.what() << std::endl;
                    std::exit(1);
                }
            });
        }
    } catch (const std::exception& e) {
        std::cerr << "GigaChat4: " << e.what() << '\n';
        return 1;
    }
}
