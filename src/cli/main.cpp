#include "src/model/model_file.hpp"
#include "src/model/sorted_index.hpp"
#include "src/core/hashtable.hpp"
#include "src/runtime/transformer.hpp"
#include "src/sampling/sampler.hpp"
#include "src/sampling/priority_queue.hpp"
#include "src/sampling/tokenizer.hpp"
#include "src/core/stream.hpp"
#include "src/core/profiler.hpp"
#include "src/graph/graph.hpp"
#include "src/bench/bench.hpp"
#include <sstream>
#include <iostream>
#include <string>
#include <vector>
#include <chrono>
#include <filesystem>
#include <iomanip>
#include <random>
#include <algorithm>

using namespace core;
using namespace model;
using namespace runtime;
using namespace sampling;

void PrintUsage() {
    std::cout << "Использование:\n"
                 << "  gpt2_inference --help\n"
                 << "  gpt2_inference inspect <model_path>\n"
                << "  gpt2_inference generate --model <path> [--prompt \"...\"] [--tokens \"1,2,3\"] [--vocab <path>] [--merges <path>] [--max_new N] [--sampler greedy|topk|topp] [--window W]\n"
                << "  gpt2_inference bench --model <path> --iters N\n"
                << "  gpt2_inference bench index --model <path> [--iters N] [--queries N] [--miss_rate R] [--seed S] [--csv <path>]\n"
                << "  gpt2_inference bench sampler [--iters N] [--vocab N] [--k K] [--p P] [--seed S] [--csv <path>] [--no_top_p_topk]\n"
                << "  gpt2_inference bench all --model <path> [--csv_dir <dir>] [--iters N] [--queries N] [--miss_rate R] [--seed S] [--vocab N] [--k K] [--p P] [--no_top_p_topk]\n"
                << "  gpt2_inference bench graph [--csv <path>]\n\n"
                << "Приоритет ввода для generate: --tokens > --prompt (нужны --vocab и --merges) > дефолтные токены {1,2,3}\n"
                << "Sampler ограничения: topk использует k=5, topp использует p=0.9, seed=42 (фиксировано)\n\n"
                << "Примеры:\n"
                << "  gpt2_inference generate --model models/gpt2.lmod --prompt \"Hello\" --vocab models/gpt2_vocab.bin --merges models/gpt2_merges.txt --max_new 10 --sampler greedy\n"
                << "  gpt2_inference generate --model models/gpt2.lmod --tokens \"1,2,3\" --max_new 5 --sampler greedy\n";
}

void PrintGenerateHelp() {
    std::cout << "Generate: текстовый prompt или токены\n"
                 << "  gpt2_inference generate --model <path> [--prompt \"...\"] [--tokens \"1,2,3\"] [--vocab <path>] [--merges <path>] [--max_new N] [--sampler greedy|topk|topp] [--window W]\n\n"
                 << "Приоритет ввода: --tokens > --prompt (нужны --vocab и --merges) > дефолтные токены {1,2,3}\n"
                 << "Sampler ограничения: topk использует k=5, topp использует p=0.9, seed=42 (фиксировано)\n\n"
                 << "Примеры:\n"
                 << "  gpt2_inference generate --model models/gpt2.lmod --prompt \"The meaning of life\" --vocab models/gpt2_vocab.bin --merges models/gpt2_merges.txt --max_new 10 --sampler greedy\n"
                 << "  gpt2_inference generate --model models/gpt2.lmod --tokens \"1,2,3,4\" --max_new 5 --sampler greedy\n";
}

void CmdInspect(const std::string& path) {
    auto stream_exp = FileStream::Open(path);
    if (!stream_exp.HasValue()) {
        std::cerr << "Error: " << stream_exp.GetStatus().ToString() << "\n";
        return;
    }
    auto stream = std::move(stream_exp).Value();
    ModelFile model(std::move(stream));
    Status s = model.Load();
    if (!s.IsOk()) {
        std::cerr << "Error: " << s.ToString() << "\n";
        return;
    }
    
    const auto& header = model.GetHeader();
    std::cout << "Model: " << path << "\n";
    std::cout << "Format: " << std::string(header.magic, 4) << " v" << header.version 
              << " (" << (header.endianness == 0 ? "little-endian" : "big-endian") << ")\n";
    
    auto names = model.GetTensorNames();
    std::cout << "Tensors (" << names.size() << "):\n";
    
    std::cout << std::left << std::setw(45) << "Name" 
              << std::setw(10) << "DType" 
              << std::setw(20) << "Shape" 
              << std::setw(15) << "Offset" 
              << std::setw(15) << "Size" << "\n";
    std::cout << std::string(105, '-') << "\n";

    uint64_t total_data_size = 0;
    for (const auto& name : names) {
        auto info_exp = model.GetTensorInfo(name);
        if (!info_exp.HasValue()) continue;
        const auto& info = info_exp.Value();
        total_data_size += info.size;

        std::stringstream shape_ss;
        shape_ss << "[";
        for (size_t i = 0; i < info.shape.size(); ++i) {
            shape_ss << info.shape[i] << (i == info.shape.size() - 1 ? "" : ", ");
        }
        shape_ss << "]";

        std::string dtype_str;
        switch(info.dtype) {
            case DType::FP32: dtype_str = "fp32"; break;
            case DType::FP16: dtype_str = "fp16"; break;
            case DType::INT8: dtype_str = "int8"; break;
            case DType::INT32: dtype_str = "int32"; break;
            default: dtype_str = "unknown"; break;
        }

        std::cout << std::left << std::setw(45) << name 
                  << std::setw(10) << dtype_str 
                  << std::setw(20) << shape_ss.str() 
                  << std::setw(15) << info.offset 
                  << std::setw(15) << info.size << "\n";
    }
    std::cout << std::string(105, '-') << "\n";
    std::cout << "Total data size: " << total_data_size << " bytes\n";
    std::cout << "Model loaded successfully.\n";
}

void CmdGenerate(const std::string& model_path, const std::string& prompt, const std::string& tokens_str, 
                 const std::string& vocab_path, const std::string& merges_path,
                 int max_new, const std::string& sampler_type, int window_size) {
    std::cout << "Generating with " << model_path << "...\n";
    
    auto stream_exp = FileStream::Open(model_path);
    if (!stream_exp.HasValue()) {
        std::cerr << "Error: " << stream_exp.GetStatus().ToString() << "\n";
        return;
    }
    auto stream = std::move(stream_exp).Value();
    ModelFile model(std::move(stream));
    Status s = model.Load();
    if (!s.IsOk()) {
        std::cerr << "Error: " << s.ToString() << "\n";
        return;
    }
    
    TransformerConfig config;
    auto wte_info = model.GetTensorInfo("transformer.wte.weight");
    if (!wte_info.HasValue()) wte_info = model.GetTensorInfo("wte.weight");

    if (wte_info.HasValue()) {
        config.vocab_size = wte_info.Value().shape[0];
        config.n_embd = wte_info.Value().shape[1];
    } else {
        config.vocab_size = 50257;
        config.n_embd = 768;
    }
    
    int layers = 0;
    while (true) {
        std::string layer_name = "transformer.h." + std::to_string(layers) + ".ln_1.weight";
        if (!model.GetTensorInfo(layer_name).HasValue()) {
            layer_name = "h." + std::to_string(layers) + ".ln_1.weight";
            if (!model.GetTensorInfo(layer_name).HasValue()) break;
        }
        layers++;
    }
    if (layers > 0) config.n_layer = layers;
    else config.n_layer = 12;

    if (config.n_embd % 64 == 0) config.n_head = config.n_embd / 64;
    else config.n_head = 1;

    config.max_ctx = 1024;
    if (window_size > 0) {
        if (window_size > config.max_ctx) {
            std::cerr << "Error: --window exceeds max context length\n";
            return;
        }
        config.window = window_size;
    }
    config.eps = 1e-5f;
    
    TransformerRuntime runtime(model, config);
    s = runtime.Init();
    if (!s.IsOk()) {
        std::cerr << "Error: " << s.ToString() << "\n";
        return;
    }
    
    Sampler sampler(42);
    Tokenizer tokenizer;
    bool has_tokenizer = false;
    if (!vocab_path.empty() && !merges_path.empty()) {
        s = tokenizer.Load(vocab_path, merges_path);
        if (s.IsOk()) has_tokenizer = true;
        else std::cerr << "Warning: Failed to load tokenizer: " << s.ToString() << "\n";
    }
    if (!prompt.empty() && !has_tokenizer) {
        if (tokens_str.empty()) {
            std::cerr << "Warning: Указан --prompt, но токенизатор не загружен. "
                         "Добавьте --vocab <path> и --merges <path>. "
                         "Будут использованы дефолтные токены {1,2,3}.\n";
        } else {
            std::cerr << "Warning: Указан --prompt, но токенизатор не загружен. "
                         "Добавьте --vocab <path> и --merges <path>. "
                         "Будут использованы --tokens.\n";
        }
    }
    
    std::vector<int> tokens;
    if (!tokens_str.empty()) {
        std::stringstream ss(tokens_str);
        std::string item;
        while (std::getline(ss, item, ',')) {
            tokens.push_back(std::stoi(item));
        }
    } else if (!prompt.empty() && has_tokenizer) {
        tokens = tokenizer.Encode(prompt);
    } else {
        tokens = {1, 2, 3}; 
    }
    
    std::cout << "Prompt tokens: ";
    for (int t : tokens) std::cout << t << " ";
    std::cout << "\n";

    auto logits_exp = runtime.Forward(tokens);
    if (!logits_exp.HasValue()) {
        std::cerr << "Error: " << logits_exp.GetStatus().ToString() << "\n";
        return;
    }
    auto logits = logits_exp.Value();
    
    std::cout << "Output: ";
    for (int i = 0; i < max_new; ++i) {
        int next_token = 0;
        if (sampler_type == "greedy") {
            next_token = sampler.SampleGreedy(logits.View());
        } else if (sampler_type == "topk") {
            next_token = sampler.SampleTopK(logits.View(), 5);
        } else if (sampler_type == "topp") {
            next_token = sampler.SampleTopP(logits.View(), 0.9f);
        } else {
            next_token = sampler.SampleGreedy(logits.View());
        }
        
        if (has_tokenizer) {
            std::cout << tokenizer.Decode({next_token}) << std::flush;
        } else {
            std::cout << next_token << " " << std::flush;
        }
        
        logits_exp = runtime.Forward({next_token});
        if (!logits_exp.HasValue()) break;
        logits = logits_exp.Value();
    }
    std::cout << "\n";
}

void CmdBench(const std::string& model_path, int iters) {
    std::cout << "Running benchmarks (iters=" << iters << ")...\n";
    Profiler profiler;

    auto stream_exp = FileStream::Open(model_path);
    if (!stream_exp.HasValue()) {
        std::cerr << "Error: " << stream_exp.GetStatus().ToString() << "\n";
        return;
    }
    auto stream = std::move(stream_exp).Value();
    ModelFile model(std::move(stream));
    Status s = model.Load();
    if (!s.IsOk()) {
        std::cerr << "Error: " << s.ToString() << "\n";
        return;
    }

    auto names = model.GetTensorNames();
    if (names.empty()) {
        std::cerr << "Error: No tensors in model\n";
        return;
    }

    SortedIndex<std::string, TensorMeta> s_index;
    HashTable<std::string, TensorMeta> h_index;

    for (const auto& name : names) {
        auto info_exp = model.GetTensorInfo(name);
        if (info_exp.HasValue()) {
            s_index.Add(name, info_exp.Value());
            h_index.Add(name, info_exp.Value());
        }
    }

    {
        Timer t("Index_HashTable_Lookup", profiler);
        for (int i = 0; i < iters; ++i) {
            for (const auto& name : names) {
                (void)h_index.Get(name);
            }
        }
    }

    {
        Timer t("Index_SortedIndex_Lookup", profiler);
        for (int i = 0; i < iters; ++i) {
            for (const auto& name : names) {
                (void)s_index.Get(name);
            }
        }
    }

    const int vocab_size = 50257;
    std::vector<float> logits_data(vocab_size);
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-10.0f, 10.0f);
    for (float& x : logits_data) x = dist(rng);

    const int k = 50;
    struct TokenProb {
        int id;
        float val;
        bool operator>(const TokenProb& other) const { return val > other.val; }
    };

    {
        Timer t("Sampler_Heap_TopK", profiler);
        for (int i = 0; i < iters; ++i) {
            TopKQueue<TokenProb> pq(k);
            for (int j = 0; j < vocab_size; ++j) {
                pq.Push({j, logits_data[j]});
            }
            auto res = pq.GetTopK();
            (void)res;
        }
    }

    {
        Timer t("Sampler_Sort_TopK", profiler);
        for (int i = 0; i < iters; ++i) {
            std::vector<TokenProb> tokens(vocab_size);
            for (int j = 0; j < vocab_size; ++j) {
                tokens[j] = {j, logits_data[j]};
            }
            std::sort(tokens.begin(), tokens.end(), std::greater<TokenProb>());
            tokens.resize(k);
            (void)tokens;
        }
    }

    profiler.ExportCSV("bench_results.csv");
}

void CmdBenchIndex(const std::string& model_path, const bench::IndexBenchConfig& config) {
    auto stream_exp = FileStream::Open(model_path);
    if (!stream_exp.HasValue()) {
        std::cerr << "Error: " << stream_exp.GetStatus().ToString() << "\n";
        return;
    }
    auto stream = std::move(stream_exp).Value();
    ModelFile model(std::move(stream));
    Status s = model.Load();
    if (!s.IsOk()) {
        std::cerr << "Error: " << s.ToString() << "\n";
        return;
    }

    s = bench::RunIndexBench(model, config);
    if (!s.IsOk()) {
        std::cerr << "Error: " << s.ToString() << "\n";
    }
}

void CmdBenchSampler(const bench::SamplerBenchConfig& config) {
    Status s = bench::RunSamplerBench(config);
    if (!s.IsOk()) {
        std::cerr << "Error: " << s.ToString() << "\n";
    }
}

void CmdBenchGraph(const std::string& csv_path);

void CmdBenchAll(const std::string& model_path,
                 const std::string& csv_dir,
                 const bench::IndexBenchConfig& index_config,
                 const bench::SamplerBenchConfig& sampler_config) {
    std::error_code ec;
    std::filesystem::create_directories(csv_dir, ec);
    if (ec) {
        std::cerr << "Error: Failed to create CSV directory: " << ec.message() << "\n";
        return;
    }

    std::filesystem::path base_dir(csv_dir);
    std::string graph_csv = (base_dir / "bench_graph.csv").string();
    bench::IndexBenchConfig index_cfg = index_config;
    bench::SamplerBenchConfig sampler_cfg = sampler_config;
    index_cfg.csv_path = (base_dir / "bench_index.csv").string();
    sampler_cfg.csv_path = (base_dir / "bench_sampler.csv").string();

    CmdBenchGraph(graph_csv);
    CmdBenchIndex(model_path, index_cfg);
    CmdBenchSampler(sampler_cfg);
}

void CmdBenchGraph(const std::string& csv_path) {
    graph::Graph graph;
    core::Profiler profiler;

    tensor::Tensor input_a({2}, {1.0f, 2.0f});
    tensor::Tensor input_b({2}, {3.0f, 4.0f});

    auto* node_a = graph.AddNode("InputA", graph::OpType::Input, {}, input_a);
    auto* node_b = graph.AddNode("InputB", graph::OpType::Input, {}, input_b);
    auto* node_c = graph.AddNode("AddAB", graph::OpType::Add, {&node_a->output, &node_b->output}, tensor::Tensor({2}));
    auto* node_d = graph.AddNode("GeluC", graph::OpType::Gelu, {&node_c->output}, tensor::Tensor({2}));
    auto* node_e = graph.AddNode("AddDA", graph::OpType::Add, {&node_d->output, &node_a->output}, tensor::Tensor({2}));

    graph.AddEdge(node_a, node_c);
    graph.AddEdge(node_b, node_c);
    graph.AddEdge(node_c, node_d);
    graph.AddEdge(node_d, node_e);
    graph.AddEdge(node_a, node_e);

    auto plan = graph.TopologicalSort();
    graph.Execute(plan, &profiler);
    profiler.ExportTimingsCSV(csv_path);
}

int main(int argc, char* argv[]) {
    if (argc < 2) {
        PrintUsage();
        return 1;
    }
    
    std::string command = argv[1];

    if (command == "--help" || command == "-h") {
        PrintUsage();
        return 0;
    }
    
    if (command == "inspect") {
        if (argc < 3) {
            PrintUsage();
            return 1;
        }
        CmdInspect(argv[2]);
    } else if (command == "generate") {
        std::string model_path;
        std::string prompt;
        std::string tokens_str;
        std::string vocab_path;
        std::string merges_path;
        int max_new = 20;
        std::string sampler = "greedy";
        int window_size = 0;
        bool window_set = false;
        
        for (int i = 2; i < argc; ++i) {
            std::string arg = argv[i];
            if (arg == "--help" || arg == "-h") {
                PrintGenerateHelp();
                return 0;
            }
            if (arg == "--model" && i + 1 < argc) model_path = argv[++i];
            else if (arg == "--prompt" && i + 1 < argc) prompt = argv[++i];
            else if (arg == "--tokens" && i + 1 < argc) tokens_str = argv[++i];
            else if (arg == "--vocab" && i + 1 < argc) vocab_path = argv[++i];
            else if (arg == "--merges" && i + 1 < argc) merges_path = argv[++i];
            else if (arg == "--max_new" && i + 1 < argc) max_new = std::stoi(argv[++i]);
            else if (arg == "--sampler" && i + 1 < argc) sampler = argv[++i];
            else if (arg == "--window" && i + 1 < argc) {
                window_size = std::stoi(argv[++i]);
                window_set = true;
            }
        }

        if (window_set && window_size <= 0) {
            std::cerr << "Error: --window must be a positive integer\n";
            return 1;
        }
        
        if (model_path.empty()) {
            PrintUsage();
            return 1;
        }
        
        CmdGenerate(model_path, prompt, tokens_str, vocab_path, merges_path, max_new, sampler, window_size);
    } else if (command == "bench") {
        if (argc >= 3) {
            std::string subcommand = argv[2];
            if (subcommand == "graph") {
                std::string csv_path = "bench_graph.csv";
                for (int i = 3; i < argc; ++i) {
                    std::string arg = argv[i];
                    if (arg == "--csv" && i + 1 < argc) csv_path = argv[++i];
                }
                CmdBenchGraph(csv_path);
                return 0;
            }

            if (subcommand == "all") {
                std::string model_path;
                std::string csv_dir = "bench_output";
                bench::IndexBenchConfig index_config;
                bench::SamplerBenchConfig sampler_config;

                for (int i = 3; i < argc; ++i) {
                    std::string arg = argv[i];
                    if (arg == "--model" && i + 1 < argc) model_path = argv[++i];
                    else if (arg == "--csv_dir" && i + 1 < argc) csv_dir = argv[++i];
                    else if (arg == "--iters" && i + 1 < argc) {
                        int iters = std::stoi(argv[++i]);
                        index_config.iters = iters;
                        sampler_config.iters = iters;
                    } else if (arg == "--queries" && i + 1 < argc) index_config.queries = std::stoi(argv[++i]);
                    else if (arg == "--miss_rate" && i + 1 < argc) index_config.miss_rate = std::stod(argv[++i]);
                    else if (arg == "--seed" && i + 1 < argc) {
                        uint32_t seed = static_cast<uint32_t>(std::stoul(argv[++i]));
                        index_config.seed = seed;
                        sampler_config.seed = seed;
                    } else if (arg == "--vocab" && i + 1 < argc) sampler_config.vocab_size = std::stoi(argv[++i]);
                    else if (arg == "--k" && i + 1 < argc) sampler_config.top_k = std::stoi(argv[++i]);
                    else if (arg == "--p" && i + 1 < argc) sampler_config.top_p = std::stof(argv[++i]);
                    else if (arg == "--no_top_p_topk") sampler_config.include_top_p_top_k = false;
                }

                if (model_path.empty()) {
                    PrintUsage();
                    return 1;
                }

                CmdBenchAll(model_path, csv_dir, index_config, sampler_config);
                return 0;
            }

            if (subcommand == "index") {
                std::string model_path;
                bench::IndexBenchConfig config;

                for (int i = 3; i < argc; ++i) {
                    std::string arg = argv[i];
                    if (arg == "--model" && i + 1 < argc) model_path = argv[++i];
                    else if (arg == "--iters" && i + 1 < argc) config.iters = std::stoi(argv[++i]);
                    else if (arg == "--queries" && i + 1 < argc) config.queries = std::stoi(argv[++i]);
                    else if (arg == "--miss_rate" && i + 1 < argc) config.miss_rate = std::stod(argv[++i]);
                    else if (arg == "--seed" && i + 1 < argc) config.seed = static_cast<uint32_t>(std::stoul(argv[++i]));
                    else if (arg == "--csv" && i + 1 < argc) config.csv_path = argv[++i];
                }

                if (model_path.empty()) {
                    PrintUsage();
                    return 1;
                }

                CmdBenchIndex(model_path, config);
                return 0;
            }

            if (subcommand == "sampler") {
                bench::SamplerBenchConfig config;

                for (int i = 3; i < argc; ++i) {
                    std::string arg = argv[i];
                    if (arg == "--iters" && i + 1 < argc) config.iters = std::stoi(argv[++i]);
                    else if (arg == "--vocab" && i + 1 < argc) config.vocab_size = std::stoi(argv[++i]);
                    else if (arg == "--k" && i + 1 < argc) config.top_k = std::stoi(argv[++i]);
                    else if (arg == "--p" && i + 1 < argc) config.top_p = std::stof(argv[++i]);
                    else if (arg == "--seed" && i + 1 < argc) config.seed = static_cast<uint32_t>(std::stoul(argv[++i]));
                    else if (arg == "--csv" && i + 1 < argc) config.csv_path = argv[++i];
                    else if (arg == "--no_top_p_topk") config.include_top_p_top_k = false;
                }

                CmdBenchSampler(config);
                return 0;
            }
        }

        std::string model_path;
        int iters = 100;

        for (int i = 2; i < argc; ++i) {
            std::string arg = argv[i];
            if (arg == "--model" && i + 1 < argc) model_path = argv[++i];
            else if (arg == "--iters" && i + 1 < argc) iters = std::stoi(argv[++i]);
        }

        if (model_path.empty()) {
            PrintUsage();
            return 1;
        }

        CmdBench(model_path, iters);
    } else {
        PrintUsage();
        return 1;
    }
    
    return 0;
}
