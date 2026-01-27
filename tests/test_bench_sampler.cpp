#include "src/bench/bench.hpp"
#include <cassert>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <string>

void test_bench_sampler() {
    std::cout << "Testing bench sampler..." << std::endl;

    const std::string csv_path = "bench_sampler_test.csv";
    bench::SamplerBenchConfig config;
    config.iters = 1;
    config.vocab_size = 64;
    config.top_k = 8;
    config.top_p = 0.9f;
    config.seed = 11;
    config.csv_path = csv_path;

    auto s = bench::RunSamplerBench(config);
    assert(s.IsOk());

    std::ifstream in(csv_path);
    assert(in.is_open());

    std::string header;
    assert(static_cast<bool>(std::getline(in, header)));
    assert(header == "Scenario,Params,Name,Count,Avg_ms,Min_ms,Max_ms");

    std::string row;
    assert(static_cast<bool>(std::getline(in, row)));
    assert(!row.empty());

    std::remove(csv_path.c_str());
    std::cout << "  Bench sampler passed." << std::endl;
}

int main() {
    test_bench_sampler();
    return 0;
}
