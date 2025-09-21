#ifndef __QWEN_TEXT_EMBEDDER_HPP__
#define __QWEN_TEXT_EMBEDDER_HPP__

#include <memory>
#include <string>
#include <vector>

#include "conditioner.hpp"
#include "qwen_text_encoder.hpp"
#include "qwen_tokenizer.hpp"

namespace Qwen {

    class TextEmbedder : public Conditioner {
    public:
        TextEmbedder(ggml_backend_t backend,
                      bool offload_params_to_cpu,
                      const String2GGMLType& tensor_types = {},
                      const std::string& prefix           = "text_encoder",
                      const std::string& tokenizer_dir    = "")
            : tokenizer_(tokenizer_dir),
              encoder_(std::make_shared<TextEncoderRunner>(backend, offload_params_to_cpu, tensor_types, prefix)) {}

        void alloc_params_buffer() override { encoder_->alloc_params_buffer(); }

        void free_params_buffer() override { encoder_->free_params_buffer(); }

        void get_param_tensors(std::map<std::string, struct ggml_tensor*>& tensors) override {
            encoder_->get_param_tensors(tensors, "text_encoder");
        }

        size_t get_params_buffer_size() override {
            return encoder_->get_params_buffer_size();
        }

        SDCondition get_learned_condition(ggml_context* work_ctx,
                                          int n_threads,
                                          const std::string& text,
                                          int /*clip_skip*/,
                                          int /*width*/,
                                          int /*height*/,
                                          int /*adm_in_channels*/ = -1,
                                          bool /*zero_out_masked*/ = false) override {
            return build_condition(work_ctx, n_threads, text);
        }

        std::tuple<SDCondition, std::vector<bool>> get_learned_condition_with_trigger(ggml_context* work_ctx,
                                                                                     int n_threads,
                                                                                     const std::string& text,
                                                                                     int clip_skip,
                                                                                     int width,
                                                                                     int height,
                                                                                     int /*num_input_imgs*/,
                                                                                     int adm_in_channels  = -1,
                                                                                     bool zero_out_masked = false) override {
            SDCondition cond = get_learned_condition(work_ctx,
                                                     n_threads,
                                                     text,
                                                     clip_skip,
                                                     width,
                                                     height,
                                                     adm_in_channels,
                                                     zero_out_masked);
            return std::make_tuple(cond, std::vector<bool>{false});
        }

        std::string remove_trigger_from_prompt(ggml_context* /*work_ctx*/, const std::string& prompt) override {
            return prompt;
        }

    private:
        static std::string format_prompt(const std::string& user_prompt) {
            const std::string system_prompt =
                "<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity, text, spatial relationships of the objects and background:<|im_end|>\n";
            const std::string assistant_lead = "<|im_start|>assistant\n";
            std::string formatted = system_prompt;
            formatted += "<|im_start|>user\n" + user_prompt + "<|im_end|>\n";
            formatted += assistant_lead;
            return formatted;
        }

        SDCondition build_condition(ggml_context* work_ctx, int n_threads, const std::string& prompt) {
            const size_t max_length = tokenizer_.max_length();
            std::vector<int> tokens = tokenizer_.encode(format_prompt(prompt));
            tokenizer_.pad_tokens(tokens, max_length);

            ggml_tensor* attention_mask = nullptr;
            ggml_tensor* embeddings     = encoder_->encode(work_ctx, n_threads, tokens, max_length, &attention_mask);

            ggml_tensor* pooled = ggml_new_tensor_2d(work_ctx, GGML_TYPE_F32, 1, 1);
            ggml_set_f32(pooled, 0.0f);

            return SDCondition(embeddings, pooled, nullptr);
        }

        Tokenizer tokenizer_;
        std::shared_ptr<TextEncoderRunner> encoder_;
    };

}  // namespace Qwen

#endif  // __QWEN_TEXT_EMBEDDER_HPP__
