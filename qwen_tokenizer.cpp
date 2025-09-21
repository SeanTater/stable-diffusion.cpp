#include "qwen_tokenizer.hpp"

#include "json.hpp"
#include "util.h"

#include <algorithm>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace {

    using nlohmann::json;

    std::vector<std::pair<int, std::u32string>> bytes_to_unicode() {
        std::vector<std::pair<int, std::u32string>> result;
        std::set<int> used;

        auto push_pair = [&](int value) {
            result.emplace_back(value, unicode_value_to_utf32(value));
            used.insert(value);
        };

        for (int b = static_cast<int>('!'); b <= static_cast<int>('~'); ++b) {
            push_pair(b);
        }
        for (int b = 161; b <= 172; ++b) {
            push_pair(b);
        }
        for (int b = 174; b <= 255; ++b) {
            push_pair(b);
        }

        int extra = 0;
        for (int b = 0; b < 256; ++b) {
            if (used.count(b) == 0) {
                result.emplace_back(b, unicode_value_to_utf32(256 + extra));
                ++extra;
            }
        }

        return result;
    }

    std::set<std::pair<std::u32string, std::u32string>> get_pairs(const std::vector<std::u32string>& word) {
        std::set<std::pair<std::u32string, std::u32string>> pairs;
        if (word.size() < 2) {
            return pairs;
        }

        for (size_t i = 0; i + 1 < word.size(); ++i) {
            pairs.emplace(word[i], word[i + 1]);
        }
        return pairs;
    }

}  // namespace

namespace Qwen {

    size_t Tokenizer::PairHash::operator()(const std::pair<std::u32string, std::u32string>& pair) const {
        U32Hash hasher;
        size_t h1 = hasher(pair.first);
        size_t h2 = hasher(pair.second);
        return h1 ^ (h2 + 0x9e3779b97f4a7c15ULL + (h1 << 6) + (h1 >> 2));
    }

    size_t Tokenizer::U32Hash::operator()(const std::u32string& value) const {
        size_t hash = 0xcbf29ce484222325ULL;
        for (char32_t ch : value) {
            hash ^= static_cast<uint32_t>(ch);
            hash *= 0x100000001b3ULL;
        }
        return hash;
    }

    Tokenizer::Tokenizer(const std::string& directory) {
        if (directory.empty()) {
            throw std::runtime_error(
                "Qwen tokenizer directory not provided. Set QWEN_TOKENIZER_DIR or place tokenizer/ assets next to the diffusion model.");
        }

        loaded_ = load_from_directory(directory);
        if (!loaded_) {
            throw std::runtime_error("Failed to load Qwen tokenizer assets from " + directory);
        }
    }

    bool Tokenizer::load_from_directory(const std::string& directory) {
        try {
            const std::string vocab_path  = directory + "/vocab.json";
            const std::string merges_path = directory + "/merges.txt";
            const std::string config_path = directory + "/tokenizer_config.json";

            std::ifstream vocab_stream(vocab_path);
            std::ifstream merges_stream(merges_path);
            std::ifstream config_stream(config_path);

            if (!vocab_stream || !merges_stream || !config_stream) {
                LOG_ERROR("Qwen tokenizer assets missing under '%s'", directory.c_str());
                return false;
            }

            json vocab_json;
            vocab_stream >> vocab_json;
            vocab_stream.close();

            vocab_u32_.clear();
            id_to_token_.clear();

            for (auto it = vocab_json.begin(); it != vocab_json.end(); ++it) {
                std::string utf8_token   = it.key();
                int token_id             = it.value().get<int>();
                std::u32string token_u32 = utf8_to_utf32(utf8_token);
                vocab_u32_[token_u32]    = token_id;
                id_to_token_[token_id]   = token_u32;
            }

            auto byte_unicode_pairs = bytes_to_unicode();
            byte_encoder_.clear();
            for (const auto& pair : byte_unicode_pairs) {
                byte_encoder_[pair.first] = pair.second;
            }

            bpe_ranks_.clear();
            std::string line;
            int rank = 0;
            while (std::getline(merges_stream, line)) {
                if (line.empty() || line[0] == '#') {
                    continue;
                }
                std::istringstream iss(line);
                std::string first;
                std::string second;
                if (!(iss >> first >> second)) {
                    continue;
                }
                bpe_ranks_.emplace(std::make_pair(utf8_to_utf32(first), utf8_to_utf32(second)), rank++);
            }
            merges_stream.close();

            json config_json;
            config_stream >> config_json;
            config_stream.close();

            max_length_           = config_json.value("model_max_length", static_cast<int>(max_length_));
            std::string pad_token = config_json.contains("pad_token") && !config_json["pad_token"].is_null()
                                        ? config_json["pad_token"].get<std::string>()
                                        : "<|endoftext|>";
            std::string eos_token = config_json.contains("eos_token") && !config_json["eos_token"].is_null()
                                        ? config_json["eos_token"].get<std::string>()
                                        : "<|im_end|>";
            std::string bos_token = config_json.contains("bos_token") && !config_json["bos_token"].is_null()
                                        ? config_json["bos_token"].get<std::string>()
                                        : "";

            std::vector<std::string> additional_tokens;
            if (config_json.contains("additional_special_tokens")) {
                for (const auto& item : config_json["additional_special_tokens"]) {
                    additional_tokens.push_back(item.get<std::string>());
                }
            }

            auto added_tokens = load_added_tokens(directory);
            additional_tokens.insert(additional_tokens.end(), added_tokens.begin(), added_tokens.end());

            init_special_tokens(additional_tokens, pad_token, eos_token, bos_token);

            regex_pattern_ = std::regex(
                "'s|'t|'re|'ve|'m|'ll|'d| ?[^[:space:][:alpha:][:digit:]]+|[[:alpha:]]+|[[:digit:]]+|\\s+",
                std::regex::icase);

            loaded_ = true;
            return true;
        } catch (const std::exception& ex) {
            LOG_ERROR("Failed to load Qwen tokenizer: %s", ex.what());
            return false;
        }
    }

    std::vector<std::string> Tokenizer::load_added_tokens(const std::string& directory) {
        std::vector<std::string> tokens;
        const std::string added_tokens_path = directory + "/added_tokens.json";
        std::ifstream added_stream(added_tokens_path);
        if (!added_stream) {
            return tokens;
        }

        try {
            json added_json;
            added_stream >> added_json;
            for (auto it = added_json.begin(); it != added_json.end(); ++it) {
                const std::string token  = it.key();
                int token_id             = it.value().get<int>();
                std::u32string token_u32 = utf8_to_utf32(token);
                vocab_u32_[token_u32]    = token_id;
                id_to_token_[token_id]   = token_u32;
                tokens.push_back(token);
            }
        } catch (const std::exception& ex) {
            LOG_ERROR("Failed parsing added tokens: %s", ex.what());
        }

        return tokens;
    }

    void Tokenizer::init_special_tokens(const std::vector<std::string>& additional_tokens,
                                        const std::string& pad_token,
                                        const std::string& eos_token,
                                        const std::string& bos_token) {
        std::set<std::string> dedup;
        if (!pad_token.empty()) {
            dedup.insert(pad_token);
        }
        if (!eos_token.empty()) {
            dedup.insert(eos_token);
        }
        if (!bos_token.empty()) {
            dedup.insert(bos_token);
        }
        for (const auto& token : additional_tokens) {
            dedup.insert(token);
        }

        special_tokens_sorted_.assign(dedup.begin(), dedup.end());
        std::sort(special_tokens_sorted_.begin(), special_tokens_sorted_.end(), [](const std::string& a, const std::string& b) {
            if (a.size() != b.size()) {
                return a.size() > b.size();
            }
            return a < b;
        });

        std::u32string pad_u32 = utf8_to_utf32(pad_token);
        auto pad_it            = vocab_u32_.find(pad_u32);
        if (pad_it != vocab_u32_.end()) {
            pad_token_id_ = pad_it->second;
        }
    }

    std::vector<std::pair<std::string, bool>> Tokenizer::split_with_specials(const std::string& text) const {
        std::vector<std::pair<std::string, bool>> segments;
        size_t pos = 0;
        while (pos < text.size()) {
            bool matched_special = false;
            for (const auto& special : special_tokens_sorted_) {
                if (special.empty()) {
                    continue;
                }
                if (pos + special.size() <= text.size() && text.compare(pos, special.size(), special) == 0) {
                    segments.emplace_back(special, true);
                    pos += special.size();
                    matched_special = true;
                    break;
                }
            }
            if (matched_special) {
                continue;
            }

            size_t next = text.size();
            for (const auto& special : special_tokens_sorted_) {
                if (special.empty()) {
                    continue;
                }
                size_t candidate = text.find(special, pos);
                if (candidate != std::string::npos) {
                    next = std::min(next, candidate);
                }
            }

            segments.emplace_back(text.substr(pos, next - pos), false);
            pos = next;
        }
        return segments;
    }

    std::vector<std::string> Tokenizer::pre_tokenize(const std::string& text) const {
        std::vector<std::string> tokens;
        if (text.empty()) {
            return tokens;
        }

        auto begin    = std::sregex_iterator(text.begin(), text.end(), regex_pattern_);
        auto end      = std::sregex_iterator();
        size_t cursor = 0;
        for (auto it = begin; it != end; ++it) {
            const std::smatch& match = *it;
            if (match.position() > static_cast<int>(cursor)) {
                tokens.emplace_back(text.substr(cursor, match.position() - cursor));
            }
            tokens.push_back(match.str());
            cursor = match.position() + match.length();
        }
        if (cursor < text.size()) {
            tokens.emplace_back(text.substr(cursor));
        }

        return tokens;
    }

    std::u32string Tokenizer::bpe(const std::u32string& token) const {
        if (token.empty()) {
            return token;
        }

        std::vector<std::u32string> word;
        word.reserve(token.size());
        for (char32_t ch : token) {
            word.emplace_back(1, ch);
        }

        auto pairs = get_pairs(word);
        if (pairs.empty()) {
            return token;
        }

        while (true) {
            auto min_pair = pairs.end();
            int best_rank = std::numeric_limits<int>::max();
            for (auto it = pairs.begin(); it != pairs.end(); ++it) {
                auto rank_it = bpe_ranks_.find(*it);
                if (rank_it == bpe_ranks_.end()) {
                    continue;
                }
                if (rank_it->second < best_rank) {
                    best_rank = rank_it->second;
                    min_pair  = it;
                }
            }

            if (min_pair == pairs.end()) {
                break;
            }

            const std::u32string& first  = min_pair->first;
            const std::u32string& second = min_pair->second;

            std::vector<std::u32string> new_word;
            size_t i = 0;
            while (i < word.size()) {
                auto it  = std::find(word.begin() + i, word.end(), first);
                size_t j = (it == word.end()) ? word.size() : static_cast<size_t>(std::distance(word.begin(), it));
                new_word.insert(new_word.end(), word.begin() + i, word.begin() + j);
                if (j == word.size()) {
                    break;
                }
                if (j < word.size() - 1 && word[j + 1] == second) {
                    new_word.push_back(first + second);
                    i = j + 2;
                } else {
                    new_word.push_back(word[j]);
                    i = j + 1;
                }
            }

            if (new_word.size() == word.size()) {
                break;
            }

            word = std::move(new_word);
            if (word.size() == 1) {
                break;
            }
            pairs = get_pairs(word);
        }

        std::u32string result;
        for (size_t idx = 0; idx < word.size(); ++idx) {
            result += word[idx];
            if (idx + 1 < word.size()) {
                result += U' ';
            }
        }
        return result;
    }

    void Tokenizer::append_token(std::vector<int>& token_ids, const std::u32string& token) const {
        auto it = vocab_u32_.find(token);
        if (it == vocab_u32_.end()) {
            throw std::runtime_error("Qwen tokenizer missing token in vocab: " + utf32_to_utf8(token));
        }
        token_ids.push_back(it->second);
    }

    std::vector<int> Tokenizer::encode_loaded(const std::string& text) const {
        std::vector<int> token_ids;
        for (const auto& segment : split_with_specials(text)) {
            if (segment.first.empty()) {
                continue;
            }
            if (segment.second) {
                append_token(token_ids, utf8_to_utf32(segment.first));
                continue;
            }

            for (const auto& piece : pre_tokenize(segment.first)) {
                if (piece.empty()) {
                    continue;
                }
                std::u32string transformed;
                transformed.reserve(piece.size());
                for (unsigned char ch : piece) {
                    transformed += byte_encoder_.at(ch);
                }

                std::u32string bpe_result = bpe(transformed);
                size_t start              = 0;
                while (start < bpe_result.size()) {
                    size_t space         = bpe_result.find(U' ', start);
                    std::u32string token = (space == std::u32string::npos)
                                               ? bpe_result.substr(start)
                                               : bpe_result.substr(start, space - start);
                    append_token(token_ids, token);
                    if (space == std::u32string::npos) {
                        break;
                    }
                    start = space + 1;
                }
            }
        }
        if (token_ids.empty()) {
            token_ids.push_back(pad_token_id_);
        }
        return token_ids;
    }

    std::vector<int> Tokenizer::encode(const std::string& text) const {
        if (!loaded_) {
            throw std::runtime_error("Qwen tokenizer not initialized");
        }
        return encode_loaded(text);
    }

    void Tokenizer::pad_tokens(std::vector<int>& tokens, size_t max_length) const {
        if (tokens.size() < max_length) {
            tokens.resize(max_length, pad_token_id_);
        } else if (tokens.size() > max_length) {
            tokens.resize(max_length);
        }
    }

}  // namespace Qwen
