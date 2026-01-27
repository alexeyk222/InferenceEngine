#include "src/runtime/transformer.hpp"
#include "src/core/stream.hpp"
#include "src/model/model_format.hpp"
#include "tests/lmod_test_utils.hpp"
#include <cassert>
#include <iostream>
#include <fstream>
#include <vector>
#include <cstring>
#include <string>

using namespace runtime;
using namespace model;
using namespace core;

void test_runtime() {
    std::cout << "Testing TransformerRuntime..." << std::endl;

    const std::string filename = "test_model_runtime.lmod";
    testutils::CreateTinyModel(filename);

    auto stream_exp = FileStream::Open(filename);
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

    TransformerConfig bad_config = config;
    bad_config.n_layer = 1;
    TransformerRuntime bad_runtime(model, bad_config);
    Status bad_status = bad_runtime.Init();
    assert(!bad_status.IsOk());
    assert(bad_status.Code() == StatusCode::NotFound);
    assert(bad_status.Message().find("ln_1.weight") != std::string::npos);
    
    auto logits_exp = runtime.Forward({0});
    assert(logits_exp.HasValue());
    auto logits = logits_exp.Value();
    
    assert(logits.Shape().size() == 2); // [1, vocab_size]
    assert(logits.Shape()[1] == 10);
    
    std::cout << "  Runtime Forward passed." << std::endl;
    
    std::remove(filename.c_str());
}

int main() {
    test_runtime();
    return 0;
}
