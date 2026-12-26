#pragma once

#include "ggml-cpp.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

struct llama_model;
struct llama_ubatch;
class llm_graph_result;

enum llama_glp_layout : int32_t {
    LLAMA_GLP_LAYOUT_ADD_LEGACY = 0, // llama.cpp additive (no glp.* keys)
    LLAMA_GLP_LAYOUT_GLP        = 1, // GLP v1..v6 (glp.* keys present)
};

enum llama_glp_mode : int32_t {
    LLAMA_GLP_MODE_ADD     = 0,
    LLAMA_GLP_MODE_PROJECT = 1,
};

enum llama_glp_clamp : int32_t {
    LLAMA_GLP_CLAMP_NONE = 0,
    LLAMA_GLP_CLAMP_RELU = 1,
};

enum llama_glp_stream_conv : int32_t {
    LLAMA_GLP_STREAM_MEAN       = 0,
    LLAMA_GLP_STREAM_PER_STREAM = 1,
    LLAMA_GLP_STREAM_CONCAT     = 2,
    LLAMA_GLP_STREAM_SINGLE     = 3,
};

enum llama_glp_apply_scope : int32_t {
    LLAMA_GLP_SCOPE_ALL         = 0,
    LLAMA_GLP_SCOPE_DECODE_ONLY = 1,
};

enum llama_glp_hook_site : int32_t {
    LLAMA_GLP_SITE_RESIDUAL      = 0,
    LLAMA_GLP_SITE_ATTN_OUT      = 1,
    LLAMA_GLP_SITE_FFN_OUT       = 2,
    LLAMA_GLP_SITE_ROUTER_LOGITS = 3,
};

struct llama_glp_layer {
    int32_t layer_id = 0;

    // Host FP32 copies (unit-normalized write dirs for project mode; raw for add mode)
    std::vector<float> dirs;    // [rank * width]
    std::vector<float> probes;  // empty if orthogonal, else [rank * width]
    std::vector<float> alphas;  // [rank]
    std::vector<float> biases;  // empty if none, else [rank]
    float tau      = 0.0f;
    float knee     = 0.0f;
    std::vector<float> mod_vec; // empty if none, else [width]
    float mod_bias = 0.0f;

    // Device-resident GGML tensors (allocated on model.select_buft(layer_id))
    ggml_tensor * t_V_T       = nullptr; // [rank, width] F32 (transposed write basis)
    ggml_tensor * t_W         = nullptr; // [width, rank] F32 (read basis: probes or dirs)
    ggml_tensor * t_alphas    = nullptr; // [rank, 1] F32
    ggml_tensor * t_biases    = nullptr; // [rank, 1] F32 (optional)
    ggml_tensor * t_mod       = nullptr; // [width, 1] F32 (optional)
    ggml_tensor * t_add_delta = nullptr; // [width, 1] F32 (for add mode: sum_j alpha_j * d_j)
};

struct llama_glp_vector {
    llama_glp_layout      layout            = LLAMA_GLP_LAYOUT_GLP;
    llama_glp_mode        mode              = LLAMA_GLP_MODE_PROJECT;
    uint32_t              spec_version      = 1;
    uint32_t              rank              = 1;
    uint32_t              width             = 0;
    std::string           hook_point        = "residual_stream_post_layer";
    llama_glp_hook_site   hook_site         = LLAMA_GLP_SITE_RESIDUAL;
    float                 alpha_default     = 1.0f;
    llama_glp_clamp       clamp             = LLAMA_GLP_CLAMP_NONE;
    float                 clamp_tau         = 0.0f;
    llama_glp_stream_conv stream_convention = LLAMA_GLP_STREAM_SINGLE;
    llama_glp_apply_scope apply_scope       = LLAMA_GLP_SCOPE_ALL;
    bool                  preserve_norm     = false;
    bool                  oblique           = false;
    bool                  is_noop           = false;

    // GLP v6: prompt-latched early-layer gate & per-token modulator sharpness
    bool               has_gate   = false;
    int32_t            gate_layer = 0;
    std::vector<float> gate_vec;  // [width]
    float              gate_bias  = 0.0f;
    float              gate_beta  = 4.0f;
    float              gate_floor = 0.05f;
    float              gate_ceil  = 0.95f;
    float              mod_beta   = 1.0f;

    std::string              content_sha256;
    std::string              runtime_digest;
    std::vector<std::string> warnings;

    // Provenance metadata (non-fatal checks)
    std::string env_quant_sha256;
    std::string env_kv_cache_quant;

    std::vector<llama_glp_layer> layers; // sorted ascending by layer_id

    // Device-resident gate tensor & GGML buffer ownership
    ggml_tensor * t_gate = nullptr; // [width, 1] F32
    std::vector<ggml_context_ptr>        ctxs;
    std::vector<ggml_backend_buffer_ptr> bufs;

    const llama_glp_layer * find_layer(int32_t layer_id) const;

    // Parse & fail-closed validate GLP v1..v6 or llama.cpp additive GGUF bytes and upload tensors
    static std::shared_ptr<llama_glp_vector> load_bytes(
            const llama_model & model,
            const uint8_t     * data,
            size_t              size,
            std::string       & err_out);

    static std::shared_ptr<llama_glp_vector> load_file(
            const llama_model & model,
            const std::string & path,
            std::string       & err_out);

    // Clone with a scalar alpha_override (for "<name>:<alpha>" syntax), recomputing runtime_digest
    std::shared_ptr<llama_glp_vector> clone_with_alpha(
            const llama_model & model,
            float               alpha_override,
            std::string       & err_out) const;

    // Exact FP32 CPU reference helpers (for parity tests)
    float eval_gate_cpu(const float * h_row) const;
    void  apply_cpu(float * h, size_t n_tokens, int32_t layer_id, float gate_scale = 1.0f) const;

    // Upload device tensors onto the model's per-layer backend buffers
    bool upload_device_tensors(const llama_model & model, std::string & err_out);
    void recompute_runtime_digest();
};

struct llama_glp_runtime_state {
    std::shared_ptr<const llama_glp_vector> vec;
    int32_t  steer_from_pos = -1;   // -1: all positions; >= 0: decode_only floor (T - 1)
    int32_t  gate_eval_pos  = -1;   // -1: do not evaluate gate in this pass; >= 0: pos T - 1
    float    gate_scale     = 1.0f; // latched gate multiplier (0.0 while unlatched for gated vectors)
    bool     gate_latched   = false;
    uint64_t version        = 0;

    bool active() const {
        return vec != nullptr && !vec->is_noop;
    }
};

struct llama_capture_plan {
    bool                 active    = false;
    uint32_t             site_mask = 1u;     // bitmask of (1u << llama_glp_hook_site)
    std::vector<int32_t> layers;             // sorted unique layer ids
    std::vector<int32_t> global_positions;   // sorted unique global token positions
    uint64_t             version   = 0;

    bool wants_layer(int32_t il) const;
    bool wants_site_layer(llama_glp_hook_site site, int32_t il) const;
};

// Apply GLP v1..v6 operator (including gate-before-steer at gate_layer) at the requested hook site.
// Updates `t_gate_io` when gate_layer evaluates the prompt-latched gate in-graph on residual_stream_post_layer.
ggml_tensor * llama_glp_build_layer(
        ggml_context                  * ctx0,
        llm_graph_result              * res,
        const llama_ubatch            & ubatch,
        ggml_tensor                   * cur,
        int32_t                         il,
        const llama_glp_runtime_state & rt,
        ggml_tensor                  *& t_gate_io,
        ggml_tensor                  *& t_pos_mask_io,
        llama_glp_hook_site             site = LLAMA_GLP_SITE_RESIDUAL);

// Attach post-apply activation capture at layer `il` and `site` if `plan` selects it.
void llama_glp_build_capture(
        ggml_context             * ctx0,
        llm_graph_result         * res,
        const llama_ubatch       & ubatch,
        ggml_tensor              * cur,
        int32_t                    il,
        const llama_capture_plan & plan,
        ggml_tensor             *& t_cap_rows_io,
        llama_glp_hook_site        site = LLAMA_GLP_SITE_RESIDUAL);

// Utility: SHA-256 hex digest (lowercase 64 chars)
std::string llama_glp_sha256_hex(const uint8_t * data, size_t len);
