#include "qwen_image.hpp"

#include "ggml_extend.hpp"
#include "util.h"

#include <algorithm>

namespace QwenImage {

    QwenImageRunner::QwenImageRunner(ggml_backend_t backend,
                                     bool offload_params_to_cpu,
                                     const String2GGMLType& tensor_types,
                                     const std::string& prefix,
                                     bool flash_attn)
        : backend_(backend),
          offload_params_(offload_params_to_cpu),
          flash_attn_(flash_attn),
          prefix_(prefix) {
        (void)tensor_types;
    }

    std::string QwenImageRunner::get_desc() const {
        return "qwen-image-transformer";
    }

    void QwenImageRunner::alloc_params_buffer() {
        if (!params_buffer_.empty()) {
            return;
        }
        params_buffer_.resize(1);
    }

    void QwenImageRunner::free_params_buffer() {
        params_buffer_.clear();
    }

    void QwenImageRunner::free_compute_buffer() {
        graph_.buffer.clear();
        graph_.ctx = nullptr;
    }

    void QwenImageRunner::get_param_tensors(std::map<std::string, struct ggml_tensor*>& tensors,
                                            const std::string& prefix) {
        (void)tensors;
        (void)prefix;
        LOG_DEBUG("QwenImageRunner::get_param_tensors stub for prefix %s", prefix_.c_str());
    }

    size_t QwenImageRunner::get_params_buffer_size() const {
        return params_buffer_.size();
    }

    namespace {

        struct ggml_tensor* pack_latents(struct ggml_context* ctx, struct ggml_tensor* latents, int64_t patch_size) {
            GGML_ASSERT(ggml_n_dims(latents) == 4);
            int64_t W = latents->ne[0];
            int64_t H = latents->ne[1];
            int64_t C = latents->ne[2];
            int64_t N = latents->ne[3];

            GGML_ASSERT(W % patch_size == 0 && H % patch_size == 0);

            int64_t p = patch_size;
            int64_t h = H / p;
            int64_t w = W / p;

            auto x = ggml_reshape_4d(ctx, latents, p, w, p, h * C * N);
            x      = ggml_cont(ctx, ggml_permute(ctx, x, 0, 2, 1, 3));
            x      = ggml_reshape_4d(ctx, x, p * p, w * h, C, N);
            x      = ggml_cont(ctx, ggml_permute(ctx, x, 0, 2, 1, 3));
            x      = ggml_reshape_3d(ctx, x, p * p * C, w * h, N);
            return x;
        }

        struct ggml_tensor* unpack_latents(struct ggml_context* ctx,
                                          struct ggml_tensor* packed,
                                          int64_t height,
                                          int64_t width,
                                          int64_t patch_size) {
            GGML_ASSERT(ggml_n_dims(packed) == 3);
            int64_t p       = patch_size;
            int64_t N       = packed->ne[2];
            int64_t patches = packed->ne[1];
            int64_t C       = packed->ne[0] / (p * p);
            int64_t h       = height / p;
            int64_t w       = width / p;

            GGML_ASSERT(h * w == patches);
            GGML_ASSERT(C * p * p == packed->ne[0]);

            auto x = ggml_reshape_4d(ctx, packed, p * p, C, w * h, N);
            x      = ggml_cont(ctx, ggml_permute(ctx, x, 0, 2, 1, 3));
            x      = ggml_reshape_4d(ctx, x, p, p, w, h * C * N);
            x      = ggml_cont(ctx, ggml_permute(ctx, x, 0, 2, 1, 3));
            x      = ggml_reshape_4d(ctx, x, width, height, C, N);
            return x;
        }

    }  // namespace

    QwenImage::PackedLatentsShape QwenImageRunner::infer_latent_shape(const struct ggml_tensor* latents) const {
        PackedLatentsShape shape;
        if (latents == nullptr) {
            return shape;
        }
        if (ggml_n_dims(latents) == 4) {
            shape.width    = latents->ne[0];
            shape.height   = latents->ne[1];
            shape.channels = latents->ne[2];
            shape.batch    = latents->ne[3];
            shape.patches  = (latents->ne[0] / 2) * (latents->ne[1] / 2);
        } else if (ggml_n_dims(latents) == 3) {
            shape.channels = latents->ne[0];
            shape.patches  = latents->ne[1];
            shape.batch    = latents->ne[2];
        }
        return shape;
    }

    void QwenImageRunner::ensure_graph(size_t extra_cap_bytes) {
        size_t requested = std::max<size_t>(graph_.buffer.size(), 1024 * 1024) + extra_cap_bytes;
        if (graph_.buffer.size() < requested) {
            graph_.buffer.resize(requested);
        }
    }

    struct ggml_tensor* QwenImageRunner::build_forward_graph(struct ggml_tensor* latents,
                                                             struct ggml_tensor* timesteps,
                                                             struct ggml_tensor* prompt_embeds,
                                                             struct ggml_tensor* prompt_mask,
                                                             struct ggml_tensor* guidance,
                                                             struct ggml_context* ctx) {
        (void)timesteps;
        (void)prompt_embeds;
        (void)prompt_mask;
        (void)guidance;

        if (latents == nullptr) {
            return nullptr;
        }

        constexpr int64_t kPatchSize = 2;

        auto packed = pack_latents(ctx, latents, kPatchSize);
        auto unpacked = unpack_latents(ctx, packed, latents->ne[1], latents->ne[0], kPatchSize);

        return unpacked;
    }

    void QwenImageRunner::compute(int32_t n_threads,
                                  struct ggml_tensor* latents,
                                  struct ggml_tensor* timesteps,
                                  struct ggml_tensor* prompt_embeds,
                                  struct ggml_tensor* prompt_mask,
                                  struct ggml_tensor* guidance,
                                  struct ggml_tensor** output,
                                  struct ggml_context* output_ctx) {
        (void)n_threads;

        LOG_ERROR("Qwen-Image runner compute() not yet implemented");

        PackedLatentsShape shape = infer_latent_shape(latents);
        LOG_DEBUG("Qwen latent shape (batch=%d channels=%d width=%d height=%d patches=%d)",
                  shape.batch,
                  shape.channels,
                  shape.width,
                  shape.height,
                  shape.patches);

        if (graph_.ctx != nullptr) {
            ggml_free(graph_.ctx);
            graph_.ctx = nullptr;
        }

        ensure_graph();

        struct ggml_init_params ggml_params = {
            /*.mem_size   =*/graph_.buffer.size(),
            /*.mem_buffer =*/graph_.buffer.data(),
            /*.no_alloc   =*/false,
        };

        graph_.ctx = ggml_init(ggml_params);
        if (graph_.ctx == nullptr) {
            LOG_ERROR("QwenImageRunner: failed to init ggml context");
            return;
        }

        struct ggml_tensor* graph_output = build_forward_graph(latents,
                                                               timesteps,
                                                               prompt_embeds,
                                                               prompt_mask,
                                                               guidance,
                                                               graph_.ctx);

        if (graph_output == nullptr) {
            LOG_ERROR("QwenImageRunner: forward graph not built");
        }

        if (output != nullptr) {
            *output = graph_output;
        }

        (void)output_ctx;
    }

}  // namespace QwenImage
