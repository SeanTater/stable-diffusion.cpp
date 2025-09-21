#ifndef __QWEN_TEXT_ENCODER_HPP__
#define __QWEN_TEXT_ENCODER_HPP__

#include <map>
#include <memory>
#include <string>
#include <vector>

#include "ggml_extend.hpp"
#include "model.h"

namespace Qwen {

    class TextEncoderRunner : public GGMLRunner {
    public:
        TextEncoderRunner(ggml_backend_t backend,
                          bool offload_params_to_cpu,
                          const String2GGMLType& tensor_types,
                          const std::string& prefix);

        std::string get_desc() override { return "qwen-text-encoder"; }

        void get_param_tensors(std::map<std::string, ggml_tensor*>& tensors, const std::string& prefix);

        ggml_tensor* encode(struct ggml_context* work_ctx,
                            int n_threads,
                            const std::vector<int>& token_ids,
                            size_t max_length,
                            ggml_tensor** attention_mask = nullptr);

        struct Config {
            static constexpr int64_t hidden_size       = 3584;
            static constexpr int64_t intermediate_size = 18944;
            static constexpr int64_t num_attention_heads = 28;
            static constexpr int64_t num_kv_heads      = 4;
            static constexpr int64_t num_layers        = 28;
            static constexpr int64_t vocab_size        = 152064;
            static constexpr int64_t pad_token_id      = 151643;
            static constexpr float rms_norm_eps        = 1e-6f;
        };

    private:
        struct ggml_cgraph* build_graph(struct ggml_tensor* input_ids);

        std::string prefix_;
        ggml_tensor* last_hidden_states_ = nullptr;
        std::vector<float> rope_buffer_;
        std::vector<float> mask_buffer_;
        int64_t rope_seq_len_ = -1;

        class Model;
        std::shared_ptr<Model> model_;
    };

}  // namespace Qwen

#endif  // __QWEN_TEXT_ENCODER_HPP__
