#ifndef __QWEN_IMAGE_HPP__
#define __QWEN_IMAGE_HPP__

#include <map>
#include <memory>
#include <string>
#include <vector>

#include "ggml_extend.hpp"
#include "model.h"

namespace QwenImage {

    struct PackedLatentsShape {
        int32_t batch    = 0;
        int32_t patches  = 0;
        int32_t width    = 0;
        int32_t height   = 0;
        int32_t channels = 0;
    };

    struct GraphContext {
        ggml_context* ctx = nullptr;
        std::vector<uint8_t> buffer;
    };

    class QwenImageRunner {
    public:
        QwenImageRunner(ggml_backend_t backend,
                        bool offload_params_to_cpu,
                        const String2GGMLType& tensor_types,
                        const std::string& prefix,
                        bool flash_attn);

        std::string get_desc() const;

        void alloc_params_buffer();
        void free_params_buffer();
        void free_compute_buffer();

        void get_param_tensors(std::map<std::string, struct ggml_tensor*>& tensors, const std::string& prefix);

        size_t get_params_buffer_size() const;

        void compute(int32_t n_threads,
                     struct ggml_tensor* latents,
                     struct ggml_tensor* timesteps,
                     struct ggml_tensor* prompt_embeds,
                     struct ggml_tensor* prompt_mask,
                     struct ggml_tensor* guidance = nullptr,
                     struct ggml_tensor** output = nullptr,
                     struct ggml_context* output_ctx = nullptr);

    private:
        ggml_backend_t backend_;
        bool offload_params_;
        bool flash_attn_;
        std::string prefix_;

        std::vector<uint8_t> params_buffer_;
        GraphContext graph_;

        PackedLatentsShape infer_latent_shape(const struct ggml_tensor* latents) const;
        void ensure_graph(size_t extra_cap_bytes = 0);
        struct ggml_tensor* build_forward_graph(struct ggml_tensor* latents,
                                                struct ggml_tensor* timesteps,
                                                struct ggml_tensor* prompt_embeds,
                                                struct ggml_tensor* prompt_mask,
                                                struct ggml_tensor* guidance,
                                                struct ggml_context* ctx);
    };

}  // namespace QwenImage

#endif  // __QWEN_IMAGE_HPP__
