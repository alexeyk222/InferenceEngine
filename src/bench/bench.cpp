#include "src/bench/bench.hpp"
#include "src/core/hashtable.hpp"
#include "src/core/profiler.hpp"
#include "src/model/sorted_index.hpp"
#include "src/sampling/priority_queue.hpp"
#include <algorithm>
#include <cmath>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace bench {

namespace {

core::Status ValidateIndexConfig(const IndexBenchConfig& config) {
    if (config.iters <= 0 || config.queries <= 0) {
        return core::Status(core::StatusCode::InvalidFormat, "Index bench requires positive iters and queries");
    }
    if (config.miss_rate < 0.0 || config.miss_rate > 1.0) {
        return core::Status(core::StatusCode::InvalidFormat, "Index bench miss_rate must be between 0 and 1");
    }
    return core::Status::Ok();
}

core::Status ValidateSamplerConfig(const SamplerBenchConfig& config) {
    if (config.iters <= 0 || config.vocab_size <= 0 || config.top_k <= 0) {
        return core::Status(core::StatusCode::InvalidFormat, "Sampler bench requires positive iters, vocab, and top_k");
    }
    if (config.top_p <= 0.0f || config.top_p > 1.0f) {
        return core::Status(core::StatusCode::InvalidFormat, "Sampler bench top_p must be between 0 and 1");
    }
    return core::Status::Ok();
}

std::vector<std::string> GenerateQueries(const std::vector<std::string>& names,
                                         int query_count,
                                         double miss_rate,
                                         uint32_t seed) {
    std::vector<std::string> queries;
    queries.reserve(static_cast<size_t>(query_count));

    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> miss_dist(0.0, 1.0);
    std::uniform_int_distribution<size_t> hit_dist(0, names.empty() ? 0 : names.size() - 1);

    for (int i = 0; i < query_count; ++i) {
        bool miss = names.empty() || miss_dist(rng) < miss_rate;
        if (miss) {
            queries.push_back("missing_" + std::to_string(seed) + "_" + std::to_string(i));
        } else {
            queries.push_back(names[hit_dist(rng)]);
        }
    }

    return queries;
}

std::string BuildIndexParams(const IndexBenchConfig& config) {
    std::ostringstream oss;
    oss << "iters=" << config.iters
        << ";queries=" << config.queries
        << ";miss_rate=" << config.miss_rate
        << ";seed=" << config.seed;
    return oss.str();
}

struct TokenScore {
    int id;
    float score;

    bool operator>(const TokenScore& other) const {
        return score > other.score;
    }
};

std::vector<TokenScore> ToVector(const core::ArraySequence<TokenScore>& data) {
    std::vector<TokenScore> result;
    result.reserve(data.GetLength());
    for (size_t i = 0; i < data.GetLength(); ++i) {
        result.push_back(data.Get(i));
    }
    return result;
}

std::vector<float> GenerateLogits(int vocab_size, uint32_t seed) {
    std::vector<float> logits(static_cast<size_t>(vocab_size));
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-10.0f, 10.0f);
    for (float& v : logits) {
        v = dist(rng);
    }
    return logits;
}

std::vector<TokenScore> BuildTokenScores(const std::vector<float>& logits) {
    std::vector<TokenScore> tokens;
    tokens.reserve(logits.size());
    for (size_t i = 0; i < logits.size(); ++i) {
        tokens.push_back({static_cast<int>(i), logits[i]});
    }
    return tokens;
}

void BenchTopKQueue(const std::vector<TokenScore>& tokens, int k, volatile size_t& sink) {
    sampling::TopKQueue<TokenScore> queue(k);
    for (const auto& token : tokens) {
        queue.Push(token);
    }
    auto top_k = queue.GetTopK();
    if (top_k.GetLength() > 0) {
        sink += static_cast<size_t>(top_k.Get(0).id);
    }
}

void BenchTopKSort(const std::vector<TokenScore>& tokens, int k, volatile size_t& sink) {
    std::vector<TokenScore> sorted = tokens;
    std::sort(sorted.begin(), sorted.end(), std::greater<TokenScore>());
    if (static_cast<int>(sorted.size()) > k) {
        sorted.resize(static_cast<size_t>(k));
    }
    if (!sorted.empty()) {
        sink += static_cast<size_t>(sorted.front().id);
    }
}

size_t CountTopP(const std::vector<TokenScore>& sorted, float p, volatile size_t& sink) {
    float max_val = sorted.front().score;
    std::vector<float> probs(sorted.size());
    double sum = 0.0;

    for (size_t i = 0; i < sorted.size(); ++i) {
        float val = std::exp(sorted[i].score - max_val);
        probs[i] = val;
        sum += val;
    }

    double cum = 0.0;
    size_t cutoff = sorted.size();
    for (size_t i = 0; i < sorted.size(); ++i) {
        probs[i] = static_cast<float>(probs[i] / sum);
        cum += probs[i];
        if (cum >= p) {
            cutoff = i + 1;
            break;
        }
    }

    if (!sorted.empty()) {
        sink += static_cast<size_t>(sorted.front().id + static_cast<int>(cutoff));
    }
    return cutoff;
}

void BenchTopP(const std::vector<TokenScore>& tokens, float p, volatile size_t& sink) {
    std::vector<TokenScore> sorted = tokens;
    std::sort(sorted.begin(), sorted.end(), std::greater<TokenScore>());
    CountTopP(sorted, p, sink);
}

void BenchTopPTopK(const std::vector<TokenScore>& tokens, int k, float p, volatile size_t& sink) {
    sampling::TopKQueue<TokenScore> queue(k);
    for (const auto& token : tokens) {
        queue.Push(token);
    }
    auto top_k = queue.GetTopK();
    if (top_k.GetLength() > 0) {
        CountTopP(ToVector(top_k), p, sink);
    }
}

std::string BuildSamplerParams(const SamplerBenchConfig& config) {
    std::ostringstream oss;
    oss << "iters=" << config.iters
        << ";vocab=" << config.vocab_size
        << ";k=" << config.top_k
        << ";p=" << config.top_p
        << ";seed=" << config.seed
        << ";topp_topk=" << (config.include_top_p_top_k ? "true" : "false")
        << ";softmax_topk=false"
        << ";softmax_topp=true";
    return oss.str();
}

core::Status RunIndexScenario(const std::vector<std::string>& names,
                              const model::SortedIndex<std::string, model::TensorMeta>& sorted_index,
                              const core::HashTable<std::string, model::TensorMeta>& hash_index,
                              const IndexBenchConfig& config,
                              double miss_rate,
                              const std::string& scenario,
                              bool append) {
    IndexBenchConfig scenario_config = config;
    scenario_config.miss_rate = miss_rate;
    auto queries = GenerateQueries(names, scenario_config.queries, scenario_config.miss_rate, scenario_config.seed);

    core::Profiler profiler;
    volatile size_t sink = 0;

    for (int i = 0; i < scenario_config.iters; ++i) {
        core::Timer timer("Index_HashTable_Lookup", profiler);
        for (const auto& query : queries) {
            sink += static_cast<size_t>(hash_index.ContainsKey(query));
        }
    }

    for (int i = 0; i < scenario_config.iters; ++i) {
        core::Timer timer("Index_SortedIndex_Lookup", profiler);
        for (const auto& query : queries) {
            sink += static_cast<size_t>(sorted_index.ContainsKey(query));
        }
    }

    (void)sink;
    profiler.ExportCSVWithParams(scenario_config.csv_path, scenario, BuildIndexParams(scenario_config), append);
    return core::Status::Ok();
}

} // namespace

core::Status RunIndexBench(model::ModelFile& model, const IndexBenchConfig& config) {
    core::Status validation = ValidateIndexConfig(config);
    if (!validation.IsOk()) {
        return validation;
    }

    auto names = model.GetTensorNames();
    if (names.empty()) {
        return core::Status(core::StatusCode::InvalidFormat, "Model has no tensors");
    }

    model::SortedIndex<std::string, model::TensorMeta> sorted_index;
    core::HashTable<std::string, model::TensorMeta> hash_index;

    for (const auto& name : names) {
        auto info_exp = model.GetTensorInfo(name);
        if (info_exp.HasValue()) {
            sorted_index.AddUnsorted(name, info_exp.Value());
            hash_index.Add(name, info_exp.Value());
        }
    }
    sorted_index.Sort();

    core::Status status = RunIndexScenario(names, sorted_index, hash_index, config, 0.0, "index_hits", false);
    if (!status.IsOk()) {
        return status;
    }

    status = RunIndexScenario(names, sorted_index, hash_index, config, 1.0, "index_misses", true);
    if (!status.IsOk()) {
        return status;
    }

    return RunIndexScenario(names, sorted_index, hash_index, config, config.miss_rate, "index_mixed", true);
}

core::Status RunSamplerBench(const SamplerBenchConfig& config) {
    SamplerBenchConfig adjusted = config;
    if (adjusted.top_k > adjusted.vocab_size) {
        adjusted.top_k = adjusted.vocab_size;
    }

    core::Status validation = ValidateSamplerConfig(adjusted);
    if (!validation.IsOk()) {
        return validation;
    }

    auto logits = GenerateLogits(adjusted.vocab_size, adjusted.seed);
    auto tokens = BuildTokenScores(logits);

    core::Profiler profiler;
    volatile size_t sink = 0;

    for (int i = 0; i < adjusted.iters; ++i) {
        core::Timer timer("Sampler_TopKQueue_NoSoftmax", profiler);
        BenchTopKQueue(tokens, adjusted.top_k, sink);
    }

    for (int i = 0; i < adjusted.iters; ++i) {
        core::Timer timer("Sampler_TopKSort_NoSoftmax", profiler);
        BenchTopKSort(tokens, adjusted.top_k, sink);
    }

    for (int i = 0; i < adjusted.iters; ++i) {
        core::Timer timer("Sampler_TopP_Softmax", profiler);
        BenchTopP(tokens, adjusted.top_p, sink);
    }

    if (adjusted.include_top_p_top_k) {
        for (int i = 0; i < adjusted.iters; ++i) {
            core::Timer timer("Sampler_TopPTopK_Softmax", profiler);
            BenchTopPTopK(tokens, adjusted.top_k, adjusted.top_p, sink);
        }
    }

    (void)sink;
    profiler.ExportCSVWithParams(adjusted.csv_path, "sampler", BuildSamplerParams(adjusted));
    return core::Status::Ok();
}

} // namespace bench
