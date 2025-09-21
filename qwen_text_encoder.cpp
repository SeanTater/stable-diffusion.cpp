#include "qwen_text_encoder.hpp"

#include "ggml_extend.hpp"
#include "model.h"
#include "rope.hpp"
#include "util.h"

#include <vector>

namespace {

    using QwenConfig = Qwen::TextEncoderRunner::Config;

    class QwenEmbedding : public GGMLBlock {
    public:
        void init_params(ggml_context* ctx, const String2GGMLType& tensor_types = {}, const std::string prefix = "") override {
            enum ggml_type wtype = get_type(prefix + "weight", tensor_types, GGML_TYPE_F32);
            params["weight"]     = ggml_new_tensor_2d(ctx, wtype, QwenConfig::hidden_size, QwenConfig::vocab_size);
        }

        ggml_tensor* forward(ggml_context* ctx, ggml_tensor* input_ids) {
            auto weight    = params["weight"];
            auto reshaped  = ggml_reshape_2d(ctx, input_ids, input_ids->ne[0], input_ids->ne[1]);
            reshaped       = ggml_reshape_3d(ctx, reshaped, reshaped->ne[0], 1, reshaped->ne[1]);
            auto embedding = ggml_get_rows(ctx, weight, reshaped);
            embedding      = ggml_reshape_3d(ctx, embedding, QwenConfig::hidden_size, input_ids->ne[0], input_ids->ne[1]);
            return embedding;
        }
    };

    class QwenMLP : public GGMLBlock {
    public:
        QwenMLP() {
            blocks["gate"] = std::make_shared<Linear>(QwenConfig::hidden_size, QwenConfig::intermediate_size, true);
            blocks["up"]   = std::make_shared<Linear>(QwenConfig::hidden_size, QwenConfig::intermediate_size, true);
            blocks["down"] = std::make_shared<Linear>(QwenConfig::intermediate_size, QwenConfig::hidden_size, true);
        }

        ggml_tensor* forward(ggml_context* ctx, ggml_tensor* hidden_states) {
            auto gate_proj = std::dynamic_pointer_cast<Linear>(blocks["gate"]);
            auto up_proj   = std::dynamic_pointer_cast<Linear>(blocks["up"]);
            auto down_proj = std::dynamic_pointer_cast<Linear>(blocks["down"]);

            auto gate = gate_proj->forward(ctx, hidden_states);
            gate      = ggml_silu(ctx, gate);
            auto up   = up_proj->forward(ctx, hidden_states);
            auto prod = ggml_mul(ctx, gate, up);
            return down_proj->forward(ctx, prod);
        }
    };

    class QwenAttention : public GGMLBlock {
    public:
        QwenAttention(bool flash_attn)
            : flash_attn_(flash_attn) {
            blocks["q_proj"] = std::make_shared<Linear>(QwenConfig::hidden_size, QwenConfig::hidden_size, true);
            blocks["k_proj"] = std::make_shared<Linear>(QwenConfig::hidden_size, QwenConfig::num_kv_heads * head_dim(), true);
            blocks["v_proj"] = std::make_shared<Linear>(QwenConfig::hidden_size, QwenConfig::num_kv_heads * head_dim(), true);
            blocks["o_proj"] = std::make_shared<Linear>(QwenConfig::hidden_size, QwenConfig::hidden_size, false);
        }

        ggml_tensor* forward(ggml_context* ctx,
                             ggml_backend_t backend,
                             ggml_tensor* hidden_states,
                             ggml_tensor* rope,
                             ggml_tensor* mask = nullptr) {
            auto q_proj = std::dynamic_pointer_cast<Linear>(blocks["q_proj"]);
            auto k_proj = std::dynamic_pointer_cast<Linear>(blocks["k_proj"]);
            auto v_proj = std::dynamic_pointer_cast<Linear>(blocks["v_proj"]);
            auto o_proj = std::dynamic_pointer_cast<Linear>(blocks["o_proj"]);

            auto q = q_proj->forward(ctx, hidden_states);
            auto k = k_proj->forward(ctx, hidden_states);
            auto v = v_proj->forward(ctx, hidden_states);

            int64_t seq_len = hidden_states->ne[1];
            int64_t batch   = hidden_states->ne[2];

            auto q4 = ggml_reshape_4d(ctx, q, head_dim(), QwenConfig::num_attention_heads, seq_len, batch);
            auto k4 = ggml_reshape_4d(ctx, k, head_dim(), QwenConfig::num_kv_heads, seq_len, batch);
            auto v4 = ggml_reshape_4d(ctx, v, head_dim(), QwenConfig::num_kv_heads, seq_len, batch);

            if (QwenConfig::num_kv_heads != QwenConfig::num_attention_heads) {
                auto k_target = ggml_new_tensor_4d(ctx, k4->type, head_dim(), QwenConfig::num_attention_heads, seq_len, batch);
                k4            = ggml_repeat(ctx, k4, k_target);
                auto v_target = ggml_new_tensor_4d(ctx, v4->type, head_dim(), QwenConfig::num_attention_heads, seq_len, batch);
                v4            = ggml_repeat(ctx, v4, v_target);
            }

            auto q_rot = apply_rope(ctx, q4, rope);
            auto k_rot = apply_rope(ctx, k4, rope);

            auto attn = ggml_nn_attention_ext(ctx,
                                              backend,
                                              q_rot,
                                              k_rot,
                                              v4,
                                              QwenConfig::num_attention_heads,
                                              mask,
                                              true,
                                              true,
                                              flash_attn_);
            attn      = o_proj->forward(ctx, attn);
            return attn;
        }

    private:
        static ggml_tensor* apply_rope(ggml_context* ctx, ggml_tensor* x, ggml_tensor* pe) {
            int64_t d_head = x->ne[0];
            int64_t n_head = x->ne[1];
            int64_t L      = x->ne[2];
            int64_t N      = x->ne[3];
            x              = ggml_cont(ctx, ggml_permute(ctx, x, 0, 2, 1, 3));
            x              = ggml_reshape_4d(ctx, x, 2, d_head / 2, L, n_head * N);
            x              = ggml_cont(ctx, ggml_permute(ctx, x, 3, 0, 1, 2));

            int64_t offset = x->nb[2] * x->ne[2];
            auto x_0       = ggml_view_3d(ctx, x, x->ne[0], x->ne[1], x->ne[2], x->nb[1], x->nb[2], offset * 0);
            auto x_1       = ggml_view_3d(ctx, x, x->ne[0], x->ne[1], x->ne[2], x->nb[1], x->nb[2], offset * 1);
            x_0            = ggml_reshape_4d(ctx, x_0, 1, x_0->ne[0], x_0->ne[1], x_0->ne[2]);
            x_1            = ggml_reshape_4d(ctx, x_1, 1, x_1->ne[0], x_1->ne[1], x_1->ne[2]);
            auto temp_x    = ggml_new_tensor_4d(ctx, x_0->type, 2, x_0->ne[1], x_0->ne[2], x_0->ne[3]);
            x_0            = ggml_repeat(ctx, x_0, temp_x);
            x_1            = ggml_repeat(ctx, x_1, temp_x);

            pe        = ggml_cont(ctx, ggml_permute(ctx, pe, 3, 0, 1, 2));
            offset    = pe->nb[2] * pe->ne[2];
            auto pe_0 = ggml_view_3d(ctx, pe, pe->ne[0], pe->ne[1], pe->ne[2], pe->nb[1], pe->nb[2], offset * 0);
            auto pe_1 = ggml_view_3d(ctx, pe, pe->ne[0], pe->ne[1], pe->ne[2], pe->nb[1], pe->nb[2], offset * 1);

            auto x_out = ggml_add_inplace(ctx, ggml_mul(ctx, x_0, pe_0), ggml_mul(ctx, x_1, pe_1));
            x_out      = ggml_reshape_3d(ctx, x_out, d_head, L, n_head * N);
            return x_out;
        }

        static int64_t head_dim() { return QwenConfig::hidden_size / QwenConfig::num_attention_heads; }

        bool flash_attn_ = false;
    };

    class QwenDecoderLayer : public GGMLBlock {
    public:
        QwenDecoderLayer(bool flash_attn) {
            blocks["input_norm"] = std::make_shared<RMSNorm>(QwenConfig::hidden_size, QwenConfig::rms_norm_eps);
            blocks["post_norm"]  = std::make_shared<RMSNorm>(QwenConfig::hidden_size, QwenConfig::rms_norm_eps);
            blocks["self_attn"]  = std::make_shared<QwenAttention>(flash_attn);
            blocks["mlp"]        = std::make_shared<QwenMLP>();
        }

        ggml_tensor* forward(ggml_context* ctx,
                             ggml_backend_t backend,
                             ggml_tensor* hidden_states,
                             ggml_tensor* rope,
                             ggml_tensor* mask = nullptr) {
            auto input_norm = std::dynamic_pointer_cast<RMSNorm>(blocks["input_norm"]);
            auto post_norm  = std::dynamic_pointer_cast<RMSNorm>(blocks["post_norm"]);
            auto attn       = std::dynamic_pointer_cast<QwenAttention>(blocks["self_attn"]);
            auto mlp        = std::dynamic_pointer_cast<QwenMLP>(blocks["mlp"]);

            auto normed = input_norm->forward(ctx, hidden_states);
            auto attn_out = attn->forward(ctx, backend, normed, rope, mask);
            hidden_states = ggml_add(ctx, hidden_states, attn_out);

            auto mlp_in   = post_norm->forward(ctx, hidden_states);
            auto mlp_out  = mlp->forward(ctx, mlp_in);
            hidden_states = ggml_add(ctx, hidden_states, mlp_out);
            return hidden_states;
        }
    };

    class QwenTextModel : public GGMLBlock {
    public:
        QwenTextModel(bool flash_attn) : flash_attn_(flash_attn) {
            blocks["embed_tokens"] = std::make_shared<QwenEmbedding>();
            for (int i = 0; i < QwenConfig::num_layers; ++i) {
                blocks["layers." + std::to_string(i)] = std::make_shared<QwenDecoderLayer>(flash_attn_);
            }
            blocks["final_norm"] = std::make_shared<RMSNorm>(QwenConfig::hidden_size, QwenConfig::rms_norm_eps);
        }

        ggml_tensor* forward(ggml_context* ctx,
                             ggml_backend_t backend,
                             ggml_tensor* input_ids,
                             ggml_tensor* rope,
                             ggml_tensor* mask) {
            auto embedding = std::dynamic_pointer_cast<QwenEmbedding>(blocks["embed_tokens"]);
            auto hidden    = embedding->forward(ctx, input_ids);

            for (int i = 0; i < QwenConfig::num_layers; ++i) {
                auto layer = std::dynamic_pointer_cast<QwenDecoderLayer>(blocks["layers." + std::to_string(i)]);
                hidden     = layer->forward(ctx, backend, hidden, rope, mask);
            }

            auto final_norm = std::dynamic_pointer_cast<RMSNorm>(blocks["final_norm"]);
            hidden          = final_norm->forward(ctx, hidden);
            return hidden;
        }

    private:
        bool flash_attn_ = false;
    };

}  // namespace

namespace Qwen {

    class TextEncoderRunner::Model : public QwenTextModel {
    public:
        Model(bool flash_attn)
            : QwenTextModel(flash_attn) {}
    };

    TextEncoderRunner::TextEncoderRunner(ggml_backend_t backend,
                                         bool offload_params_to_cpu,
                                         const String2GGMLType& tensor_types,
                                         const std::string& prefix)
        : GGMLRunner(backend, offload_params_to_cpu),
          prefix_(prefix) {
        model_ = std::make_shared<Model>(false);
        model_->init(params_ctx, tensor_types, prefix_);
    }

    void TextEncoderRunner::get_param_tensors(std::map<std::string, ggml_tensor*>& tensors, const std::string& prefix) {
        model_->get_param_tensors(tensors, prefix);
    }

    ggml_cgraph* TextEncoderRunner::build_graph(ggml_tensor* input_ids) {
        ggml_cgraph* gf = ggml_new_graph(compute_ctx);
        auto backend_ids  = to_backend(input_ids);

        static const std::vector<int> kAxesDim = {32, 48, 48};
        int axes_sum = 0;
        for (int v : kAxesDim) {
            axes_sum += v;
        }
        int64_t seq_len = input_ids->ne[0];
        if (rope_seq_len_ != seq_len) {
            rope_seq_len_ = seq_len;
            std::vector<std::vector<float>> ids(seq_len, std::vector<float>(3));
            for (int64_t i = 0; i < seq_len; ++i) {
                float pos = static_cast<float>(i);
                ids[i][0] = pos;
                ids[i][1] = pos;
                ids[i][2] = pos;
            }
            rope_buffer_ = Rope::embed_nd(ids, 1, 1000000, kAxesDim);
        }
        auto rope_tensor = ggml_new_tensor_4d(compute_ctx, GGML_TYPE_F32, 2, 2, axes_sum / 2, seq_len);
        set_backend_tensor_data(rope_tensor, rope_buffer_.data());
        rope_tensor = to_backend(rope_tensor);

        ggml_tensor* mask_tensor = nullptr;
        if (!mask_buffer_.empty()) {
            mask_tensor = ggml_new_tensor_2d(compute_ctx, GGML_TYPE_F32, seq_len, seq_len);
            set_backend_tensor_data(mask_tensor, mask_buffer_.data());
            mask_tensor = to_backend(mask_tensor);
        }

        last_hidden_states_ = model_->forward(compute_ctx, runtime_backend, backend_ids, rope_tensor, mask_tensor);
        ggml_build_forward_expand(gf, last_hidden_states_);
        return gf;
    }

    ggml_tensor* TextEncoderRunner::encode(ggml_context* work_ctx,
                                           int n_threads,
                                           const std::vector<int>& token_ids,
                                           size_t max_length,
                                           ggml_tensor** attention_mask) {
        if (token_ids.size() != max_length) {
            LOG_ERROR("Qwen tokenizer produced %zu tokens but max_length is %zu", token_ids.size(), max_length);
            return nullptr;
        }

        std::vector<int> token_buffer(token_ids.begin(), token_ids.end());
        std::vector<float> pad_flags(max_length);
        bool needs_mask = false;
        for (size_t i = 0; i < max_length; ++i) {
            bool is_pad = token_ids[i] == QwenConfig::pad_token_id;
            pad_flags[i] = is_pad ? 0.0f : 1.0f;
            needs_mask  |= is_pad;
        }
        if (needs_mask) {
            mask_buffer_.assign(max_length * max_length, 0.0f);
            const float neg_inf = -1e30f;
            for (size_t qi = 0; qi < max_length; ++qi) {
                bool q_valid = pad_flags[qi] > 0.5f;
                for (size_t kj = 0; kj < max_length; ++kj) {
                    bool k_valid = pad_flags[kj] > 0.5f;
                    float value  = 0.0f;
                    if (!q_valid || !k_valid || kj > qi) {
                        value = neg_inf;
                    }
                    mask_buffer_[qi * max_length + kj] = value;
                }
            }
        } else {
            mask_buffer_.clear();
        }

        auto input_ids = vector_to_ggml_tensor_i32(work_ctx, token_buffer);
        input_ids      = ggml_reshape_2d(work_ctx, input_ids, max_length, 1);

        auto get_graph = [&]() -> ggml_cgraph* {
            return build_graph(input_ids);
        };

        ggml_tensor* hidden_states = nullptr;
        GGMLRunner::compute(get_graph, n_threads, true, &hidden_states, work_ctx);

        // zero-out pad rows to avoid downstream noise
        for (size_t i = 0; i < max_length; ++i) {
            if (token_ids[i] == QwenConfig::pad_token_id) {
                for (int64_t c = 0; c < hidden_states->ne[0]; ++c) {
                    ggml_tensor_set_f32(hidden_states, 0.0f, c, i, 0);
                }
            }
        }

        if (attention_mask != nullptr) {
            auto mask = ggml_new_tensor_2d(work_ctx, GGML_TYPE_F32, max_length, 1);
            for (int64_t i = 0; i < static_cast<int64_t>(max_length); ++i) {
                float value = token_ids[i] == QwenConfig::pad_token_id ? 0.0f : 1.0f;
                ggml_tensor_set_f32(mask, value, i, 0, 0);
            }
            *attention_mask = mask;
        }

        return hidden_states;
    }

}  // namespace Qwen
