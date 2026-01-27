#include "tests/lmod_test_utils.hpp"
#include "src/core/stream.hpp"
#include "src/model/model_file.hpp"
#include "tests/lmod_test_utils.hpp"
#include <cassert>
#include <cstdio>
#include <iostream>

using namespace core;
using namespace model;

void test_lmod_alignment() {
    std::cout << "Testing LMOD alignment..." << std::endl;

    const std::string filename = "tiny_alignment.lmod";
    testutils::CreateTinyModel(filename);

    auto stream_exp = FileStream::Open(filename);
    assert(stream_exp.HasValue());
    ModelFile model(std::move(stream_exp.Value()));
    Status s = model.Load();
    assert(s.IsOk());

    for (const auto& name : model.GetTensorNames()) {
        auto meta_exp = model.GetTensorInfo(name);
        assert(meta_exp.HasValue());
        const auto& meta = meta_exp.Value();
        assert(meta.offset % 64 == 0);
        (void)meta;
    }

    std::remove(filename.c_str());
    std::cout << "  Alignment passed." << std::endl;
}

int main() {
    test_lmod_alignment();
    return 0;
}
