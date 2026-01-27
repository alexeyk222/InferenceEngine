#include "src/bench/bench.hpp"
#include "src/core/stream.hpp"
#include "src/model/model_file.hpp"
#include "tests/lmod_test_utils.hpp"
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>

using namespace core;
using namespace model;

void test_bench_index() {
    std::cout << "Testing bench index..." << std::endl;

    const std::string model_path = "bench_index_model.lmod";
    const std::string csv_path = "bench_index_test.csv";
    testutils::CreateTinyModel(model_path);

    auto stream_exp = FileStream::Open(model_path);
    assert(stream_exp.HasValue());
    ModelFile model(std::move(stream_exp.Value()));
    Status s = model.Load();
    assert(s.IsOk());

    bench::IndexBenchConfig config;
    config.iters = 1;
    config.queries = 5;
    config.miss_rate = 0.4;
    config.seed = 7;
    config.csv_path = csv_path;

    s = bench::RunIndexBench(model, config);
    assert(s.IsOk());

    std::ifstream in(csv_path);
    assert(in.is_open());

    std::string header;
    assert(static_cast<bool>(std::getline(in, header)));
    assert(header == "Scenario,Params,Name,Count,Avg_ms,Min_ms,Max_ms");

    std::string row;
    bool has_hits = false;
    bool has_misses = false;
    bool has_mixed = false;
    int row_count = 0;
    while (std::getline(in, row)) {
        if (row.rfind("index_hits,", 0) == 0) has_hits = true;
        if (row.rfind("index_misses,", 0) == 0) has_misses = true;
        if (row.rfind("index_mixed,", 0) == 0) has_mixed = true;
        row_count++;
    }
    if (row_count < 3 || !has_hits || !has_misses || !has_mixed) {
        std::cerr << "Expected index scenarios missing in CSV" << std::endl;
        std::exit(1);
    }

    std::remove(csv_path.c_str());
    std::remove(model_path.c_str());
    std::cout << "  Bench index passed." << std::endl;
}

int main() {
    test_bench_index();
    return 0;
}
