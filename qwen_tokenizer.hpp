#ifndef __QWEN_TOKENIZER_HPP__
#define __QWEN_TOKENIZER_HPP__

#include <regex>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

namespace Qwen {

    class Tokenizer {
    public:
        explicit Tokenizer(const std::string& directory = "");

        std::vector<int> encode(const std::string& text) const;

        void pad_tokens(std::vector<int>& tokens, size_t max_length) const;

        int pad_token_id() const { return pad_token_id_; }

        size_t max_length() const { return max_length_; }

    private:
        struct PairHash {
            size_t operator()(const std::pair<std::u32string, std::u32string>& pair) const;
        };

        struct U32Hash {
            size_t operator()(const std::u32string& value) const;
        };

        bool load_from_directory(const std::string& directory);

        std::vector<int> encode_loaded(const std::string& text) const;

        std::vector<std::pair<std::string, bool>> split_with_specials(const std::string& text) const;

        std::vector<std::string> pre_tokenize(const std::string& text) const;

        std::u32string bpe(const std::u32string& token) const;

        void append_token(std::vector<int>& token_ids, const std::u32string& token) const;

        void init_special_tokens(const std::vector<std::string>& additional_tokens,
                                 const std::string& pad_token,
                                 const std::string& eos_token,
                                 const std::string& bos_token);

        std::vector<std::string> load_added_tokens(const std::string& directory);

    private:
        bool loaded_       = false;
        int pad_token_id_  = 151643;
        size_t max_length_ = 1024;

        std::unordered_map<std::u32string, int, U32Hash> vocab_u32_;
        std::unordered_map<int, std::u32string> id_to_token_;

        std::unordered_map<std::pair<std::u32string, std::u32string>, int, PairHash> bpe_ranks_;
        std::unordered_map<int, std::u32string> byte_encoder_;

        std::vector<std::string> special_tokens_sorted_;
        std::regex regex_pattern_;
    };

}  // namespace Qwen

#endif  // __QWEN_TOKENIZER_HPP__
