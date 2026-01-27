#pragma once

#include "src/core/status.hpp"
#include "src/model/model_file.hpp"
#include <cstdint>
#include <string>

namespace bench {

struct IndexBenchConfig {
    int iters = 100;
    int queries = 1000;
    double miss_rate = 0.2;
    uint32_t seed = 42;
    std::string csv_path = "bench_index.csv";
};

struct SamplerBenchConfig {
    int iters = 100;
    int vocab_size = 50257;
    int top_k = 50;
    float top_p = 0.9f;
    uint32_t seed = 42;
    bool include_top_p_top_k = true;
    std::string csv_path = "bench_sampler.csv";
};

core::Status RunIndexBench(model::ModelFile& model, const IndexBenchConfig& config);
core::Status RunSamplerBench(const SamplerBenchConfig& config);

} // namespace bench
