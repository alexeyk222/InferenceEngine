#include "src/model/lmod_writer.hpp"
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

namespace {

std::vector<uint8_t> FloatBytes(const std::vector<float>& data) {
    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(data.data());
    return std::vector<uint8_t>(bytes, bytes + data.size() * sizeof(float));
}

model::LmodTensorSpec MakeTensor(const std::string& name,
                                 const std::vector<uint32_t>& shape,
                                 const std::vector<float>& data) {
    model::LmodTensorSpec spec{};
    spec.name = name;
    spec.dtype = model::DType::FP32;
    spec.shape = shape;
    spec.data = FloatBytes(data);
    return spec;
}

}

int main(int argc, char* argv[]) {
    std::string filename = "dummy_gpt2.lmod";
    if (argc > 1) {
        filename = argv[1];
    }

    int n_embd = 2;
    int vocab_size = 10;
    int max_ctx = 4;

    std::vector<float> wte_data(vocab_size * n_embd, 0.1f);
    std::vector<float> wpe_data(max_ctx * n_embd, 0.01f);
    std::vector<float> ln_f_g(n_embd, 1.0f);
    std::vector<float> ln_f_b(n_embd, 0.0f);
    std::vector<float> lm_head_data(vocab_size * n_embd, 0.2f);

    std::vector<model::LmodTensorSpec> tensors;
    tensors.push_back(MakeTensor("transformer.wte.weight", {static_cast<uint32_t>(vocab_size), static_cast<uint32_t>(n_embd)}, wte_data));
    tensors.push_back(MakeTensor("transformer.wpe.weight", {static_cast<uint32_t>(max_ctx), static_cast<uint32_t>(n_embd)}, wpe_data));
    tensors.push_back(MakeTensor("transformer.ln_f.weight", {static_cast<uint32_t>(n_embd)}, ln_f_g));
    tensors.push_back(MakeTensor("transformer.ln_f.bias", {static_cast<uint32_t>(n_embd)}, ln_f_b));
    tensors.push_back(MakeTensor("lm_head.weight", {static_cast<uint32_t>(vocab_size), static_cast<uint32_t>(n_embd)}, lm_head_data));

    model::WriteLmodFile(filename, tensors, 64);
    std::cout << "Created " << filename << " with " << tensors.size() << " tensors" << std::endl;
    return 0;
}
