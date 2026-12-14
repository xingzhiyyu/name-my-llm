#include "llama.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

int main(int argc, char **argv) {
    if (argc != 3) {
        std::cerr << "Usage: score_llama_tokens model.gguf max_tokens\n";
        return 2;
    }
    try {
        const int max_tokens = std::stoi(argv[2]);
        if (max_tokens < 1) {
            throw std::runtime_error("max_tokens must be positive");
        }
        llama_backend_init();
        ggml_backend_load_all();
        if (!llama_supports_gpu_offload()) {
            throw std::runtime_error("llama.cpp has no GPU backend");
        }
        auto model_params = llama_model_default_params();
        model_params.n_gpu_layers = -1;
        auto *model = llama_model_load_from_file(argv[1], model_params);
        if (!model) {
            throw std::runtime_error("Could not load model");
        }
        auto context_params = llama_context_default_params();
        context_params.n_ctx = max_tokens + 1;
        context_params.n_batch = 256;
        context_params.n_ubatch = 256;
        auto *ctx = llama_init_from_model(model, context_params);
        if (!ctx) {
            throw std::runtime_error("Could not create model context");
        }
        const auto *vocab = llama_model_get_vocab(model);
        const int vocab_size = llama_vocab_n_tokens(vocab);
        auto batch = llama_batch_init(256, 0, 1);
        std::string path;
        while (std::getline(std::cin, path)) {
            std::ifstream file(path, std::ios::binary);
            if (!file.is_open()) {
                throw std::runtime_error("Could not read " + path);
            }
            const std::string text((std::istreambuf_iterator<char>(file)), {});
            std::vector<llama_token> tokens(text.size() + 8);
            const int count = llama_tokenize(vocab, text.data(), text.size(),
                                              tokens.data(), tokens.size(), false, false);
            if (count < 2) {
                throw std::runtime_error("Could not tokenize " + path);
            }
            const int scored = std::min(count - 1, max_tokens);
            llama_memory_clear(llama_get_memory(ctx), false);
            double sum_logp = 0.0;
            for (int start = 0; start < scored; start += 256) {
                batch.n_tokens = std::min(256, scored - start);
                for (int i = 0; i < batch.n_tokens; ++i) {
                    batch.token[i] = tokens[start + i];
                    batch.pos[i] = start + i;
                    batch.n_seq_id[i] = 1;
                    batch.seq_id[i][0] = 0;
                    batch.logits[i] = true;
                }
                if (llama_decode(ctx, batch) != 0) {
                    throw std::runtime_error("llama_decode failed for " + path);
                }
                for (int i = 0; i < batch.n_tokens; ++i) {
                    const float *logits = llama_get_logits_ith(ctx, i);
                    if (!logits) {
                        throw std::runtime_error("Missing logits after decoding " + path);
                    }
                    const float max_logit = *std::max_element(logits, logits + vocab_size);
                    double normalizer = 0.0;
                    for (int token = 0; token < vocab_size; ++token) {
                        normalizer += std::exp(logits[token] - max_logit);
                    }
                    sum_logp += (logits[tokens[start + i + 1]] - max_logit) - std::log(normalizer);
                }
            }
            std::cout << scored << ' ' << (count - 1 > scored) << ' '
                      << std::setprecision(12) << sum_logp / scored << std::endl;
        }
        llama_batch_free(batch);
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
