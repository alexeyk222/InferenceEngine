#include "src/runtime/transformer.hpp"
#include "src/core/stream.hpp"
#include "src/model/model_format.hpp"
#include "tests/lmod_test_utils.hpp"
#include <cassert>
#include <iostream>
#include <fstream>
#include <vector>
#include <cstring>

using namespace runtime;
using namespace model;
using namespace core;

void test_integration() {
    std::cout << "Running Integration Test..." << std::endl;
    const std::string model_path = "tiny_integration.lmod";
    testutils::CreateTinyModel(model_path);
    
    auto stream_exp = FileStream::Open(model_path);
    assert(stream_exp.HasValue());
    auto stream = std::move(stream_exp.Value());
    ModelFile model(std::move(stream));
    Status s = model.Load();
    assert(s.IsOk());

    // Fixture only includes embeddings and final layer norm/head (no transformer blocks).
    assert(!model.GetTensorInfo("transformer.h.0.ln_1.weight").HasValue());
    
    TransformerConfig config;
    config.n_layer = 0;
    config.n_head = 1;
    config.n_embd = 2;
    config.vocab_size = 10;
    config.max_ctx = 4;
    
    TransformerRuntime runtime(model, config);
    s = runtime.Init();
    assert(s.IsOk());
    
    // 1. Prefill
    std::vector<int> prompt = {1, 2, 3};
    auto logits_exp = runtime.Forward(prompt);
    assert(logits_exp.HasValue());
    auto logits = logits_exp.Value();
    
    assert(logits.Shape().size() == 2);
    assert(logits.Shape()[1] == config.vocab_size);
    assert(runtime.GetContextLength() == 3);
    
    // 2. Step
    logits_exp = runtime.Forward({4});
    assert(logits_exp.HasValue());
    assert(runtime.GetContextLength() == 4);
    
    std::cout << "Integration Test Passed!" << std::endl;
    
    std::remove(model_path.c_str());
}

int main() {
    test_integration();
    return 0;
}
