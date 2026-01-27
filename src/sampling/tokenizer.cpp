#include "src/sampling/tokenizer.hpp"
#include "src/core/hashtable.hpp"
#include "src/core/stream.hpp"
#include <fstream>
#include <sstream>
#include <iostream>
#include <algorithm>
#include <set>

using namespace core;

namespace sampling {

Tokenizer::Tokenizer() {
    vocab_ = std::make_unique<HashTable<std::string, int>>();
    InitByteEncoder();
}

void Tokenizer::InitByteEncoder() {
    std::vector<int> bs;
    for (int b = 33; b <= 126; ++b) bs.push_back(b);
    for (int b = 161; b <= 172; ++b) bs.push_back(b);
    for (int b = 174; b <= 255; ++b) bs.push_back(b);

    std::vector<int> cs = bs;
    int n = 0;
    for (int b = 0; b < 256; ++b) {
        bool found = false;
        for (int x : bs) if (x == b) { found = true; break; }
        if (!found) {
            bs.push_back(b);
            cs.push_back(256 + n);
            n++;
        }
    }

    for (size_t i = 0; i < bs.size(); ++i) {
        uint8_t b = (uint8_t)bs[i];
        int c = cs[i];
        
        std::string s;
        if (c < 128) {
            s = std::string(1, (char)c);
        } else {
            s += (char)(0xC0 | (c >> 6));
            s += (char)(0x80 | (c & 0x3F));
        }
        byte_encoder_[b] = s;
        byte_decoder_[s] = b;
    }
}

Status Tokenizer::Load(const std::string& vocab_bin_path, const std::string& merges_txt_path) {
    auto stream_exp = FileStream::Open(vocab_bin_path);
    if (!stream_exp.HasValue()) return stream_exp.GetStatus();
    auto& stream = *stream_exp.Value();

    uint32_t num_entries;
    Status s = stream.Read(&num_entries, sizeof(num_entries), 0);
    if (!s.IsOk()) return s;

    id_to_token_.resize(num_entries);
    size_t offset = sizeof(num_entries);

    for (uint32_t i = 0; i < num_entries; ++i) {
        uint32_t len;
        s = stream.Read(&len, sizeof(len), offset);
        if (!s.IsOk()) return s;
        offset += sizeof(len);

        std::string token(len, ' ');
        s = stream.Read(&token[0], len, offset);
        if (!s.IsOk()) return s;
        offset += len;

        uint32_t token_id;
        s = stream.Read(&token_id, sizeof(token_id), offset);
        if (!s.IsOk()) return s;
        offset += sizeof(token_id);

        vocab_->Add(token, token_id);
        if (token_id < id_to_token_.size()) {
            id_to_token_[token_id] = token;
        }
    }

    std::ifstream f(merges_txt_path);
    if (!f.is_open()) return Status(StatusCode::NotFound, "Failed to open merges file");

    std::string line;
    int rank = 0;
    while (std::getline(f, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::stringstream ss(line);
        std::string a, b;
        if (ss >> a >> b) {
            merges_[{a, b}] = rank++;
        }
    }

    return Status::Ok();
}

std::vector<std::string> Tokenizer::Bpe(const std::string& token) const {
    if (token.length() <= 1) return {token};

    std::vector<std::string> word;
    for (size_t i = 0; i < token.length(); ) {
        if (((uint8_t)token[i] & 0x80) == 0) {
            word.push_back(token.substr(i, 1));
            i += 1;
        } else if (((uint8_t)token[i] & 0xE0) == 0xC0) {
            word.push_back(token.substr(i, 2));
            i += 2;
        } else if (((uint8_t)token[i] & 0xF0) == 0xE0) {
            word.push_back(token.substr(i, 3));
            i += 3;
        } else {
            word.push_back(token.substr(i, 4));
            i += 4;
        }
    }

    while (word.size() > 1) {
        int best_rank = 1e9;
        std::pair<std::string, std::string> best_pair;
        bool found = false;

        for (size_t i = 0; i < word.size() - 1; ++i) {
            auto it = merges_.find({word[i], word[i+1]});
            if (it != merges_.end()) {
                if (it->second < best_rank) {
                    best_rank = it->second;
                    best_pair = {word[i], word[i+1]};
                    found = true;
                }
            }
        }

        if (!found) break;

        std::vector<std::string> new_word;
        for (size_t i = 0; i < word.size(); ++i) {
            if (i < word.size() - 1 && word[i] == best_pair.first && word[i+1] == best_pair.second) {
                new_word.push_back(word[i] + word[i+1]);
                i++;
            } else {
                new_word.push_back(word[i]);
            }
        }
        word = std::move(new_word);
    }

    return word;
}

std::vector<int> Tokenizer::Encode(const std::string& text) const {
    std::vector<int> ids;
    
    for (size_t i = 0; i < text.length(); ) {
        std::string word;
        if (text[i] == ' ') {
            word += text[i++];
        }
        while (i < text.length() && !std::isspace(text[i])) {
            word += text[i++];
        }
        if (word.empty() && i < text.length()) {
            word += text[i++];
        }

        std::string encoded;
        for (char c : word) {
            encoded += byte_encoder_.at((uint8_t)c);
        }
        
        auto bpe_tokens = Bpe(encoded);
        for (const auto& t : bpe_tokens) {
            if (vocab_->ContainsKey(t)) {
                ids.push_back(vocab_->Get(t));
            }
        }
    }

    return ids;
}

std::string Tokenizer::Decode(const std::vector<int>& ids) const {
    std::vector<uint8_t> bytes;
    for (int id : ids) {
        if (id >= 0 && id < (int)id_to_token_.size()) {
            const std::string& token = id_to_token_[id];
            for (size_t i = 0; i < token.length(); ) {
                std::string s;
                if (((uint8_t)token[i] & 0x80) == 0) {
                    s = token.substr(i, 1);
                    i += 1;
                } else if (((uint8_t)token[i] & 0xE0) == 0xC0) {
                    s = token.substr(i, 2);
                    i += 2;
                } else if (((uint8_t)token[i] & 0xF0) == 0xE0) {
                    s = token.substr(i, 3);
                    i += 3;
                } else {
                    s = token.substr(i, 4);
                    i += 4;
                }
                if (byte_decoder_.count(s)) {
                    bytes.push_back(byte_decoder_.at(s));
                }
            }
        }
    }
    return std::string(bytes.begin(), bytes.end());
}

} // namespace sampling
