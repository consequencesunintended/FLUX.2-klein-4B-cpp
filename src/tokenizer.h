// Byte-level BPE tokenizer compatible with Qwen2TokenizerFast
#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

struct tokenizer {
    // tokens: index is the token id. merges: "left right", in order of priority.
    void init(const std::vector<std::string> & tokens,
              const std::vector<std::string> & merges,
              const std::vector<int32_t> & added_tokens);

    std::vector<int32_t> encode(const std::string & text) const;

    // Splits text like the pre-tokenizer regex of Qwen2:
    // (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
    static std::vector<std::string> split(const std::string & text);

private:
    void bpe(const std::string & word, std::vector<int32_t> & out) const;

    std::unordered_map<std::string, int32_t>     token_to_id;
    std::unordered_map<std::string, int>         merge_rank;
    std::vector<std::pair<std::string, int32_t>> added;
    std::string                                  byte_to_unicode[256];
};
