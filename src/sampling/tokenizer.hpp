#pragma once

#include "src/core/idictionary.hpp"
#include "src/core/status.hpp"
#include <string>
#include <vector>
#include <memory>
#include <map>

namespace sampling {

class Tokenizer {
public:
    Tokenizer();
    core::Status Load(const std::string& vocab_bin_path, const std::string& merges_txt_path);
    
    std::vector<int> Encode(const std::string& text) const;
    std::string Decode(const std::vector<int>& ids) const;

private:
    std::unique_ptr<core::IDictionary<std::string, int>> vocab_;
    std::vector<std::string> id_to_token_;
    
    // Merges: pair of tokens -> rank
    std::map<std::pair<std::string, std::string>, int> merges_;
    
    // GPT-2 byte-level encoder mapping
    std::map<uint8_t, std::string> byte_encoder_;
    std::map<std::string, uint8_t> byte_decoder_;
    
    void InitByteEncoder();
    std::vector<std::string> Bpe(const std::string& token) const;
};

} // namespace sampling
