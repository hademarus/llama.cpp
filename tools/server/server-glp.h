#pragma once

#include "common.h"
#include "llama.h"
#include "json.h"

#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

using json = common_json;

struct server_glp_handle_deleter {
    void operator()(llama_glp_vector_handle * ptr) const noexcept {
        if (ptr) {
            llama_glp_free(ptr);
        }
    }
};

using server_glp_handle_ptr = std::shared_ptr<llama_glp_vector_handle>;

struct server_glp_entry {
    std::string               name;
    server_glp_handle_ptr     handle;
    llama_glp_info            info = {};
    std::vector<int32_t>      layers;
    std::vector<std::string>  warnings;
    bool                      is_ephemeral = false;
};

struct server_glp_st_tensor {
    std::string          name;
    std::vector<int64_t> shape;
    std::vector<float>   data;
};

class server_glp_store {
public:
    server_glp_store() = default;

    // Load startup presets from --glp-vector and --control-vector-dir and validate --default-control-vector.
    bool init(
            const llama_model * model,
            const std::string & model_id,
            const common_params & params,
            const std::string & quant_sha256,
            const std::string & kv_cache_quant,
            std::string & err_out);

    void clear();

    bool register_bytes(
            const std::string & name,
            const uint8_t * data,
            size_t nbytes,
            bool ephemeral,
            server_glp_entry & out_entry,
            std::string & err_out);

    bool remove(const std::string & name);

    std::string default_name() const;

    // GET /v1/control_vectors payload (Protocol v1 §1.3)
    json list_json(const std::string & model_id) const;

    // Model aliases advertised in GET /v1/models (Protocol v1 §1.4.2)
    std::vector<std::string> model_aliases_for_listing(const std::string & base_model) const;

    // Tier 1 resolution (OpenAI completion endpoints): supports control_vector field,
    // <model>@<preset>, <model>@<preset>:<alpha>, <model>@stock, explicit null, and default preset.
    bool resolve_tier1(
            const json & req_body,
            server_glp_handle_ptr & out_vec,
            std::string & out_digest,
            int & out_http_status,
            std::string & out_err) const;

    // Tier 2 resolution (diagnostics endpoints): NEVER inherits default_control_vector.
    bool resolve_tier2(
            const json & req_body,
            server_glp_handle_ptr & out_vec,
            std::string & out_digest,
            int & out_http_status,
            std::string & out_err) const;

private:
    bool lookup_spec_locked(
            const std::string & spec,
            server_glp_handle_ptr & out_vec,
            std::string & out_digest,
            int & out_http_status,
            std::string & out_err) const;

    server_glp_entry make_entry(
            const std::string & name,
            server_glp_handle_ptr handle,
            bool ephemeral) const;

    mutable std::mutex mutex_;
    const llama_model * model_ = nullptr;
    std::string model_id_;
    std::string quant_sha256_;
    std::string kv_cache_quant_;
    std::string default_name_;
    std::map<std::string, server_glp_entry> entries_;
    mutable std::unordered_map<std::string, server_glp_handle_ptr> alpha_cache_;
};

// Resolve GLP v6 gate evaluation position, anchoring non-empty two-stage <think>...</think>
// assistant continuations back to the opening <think>\n token.
int32_t server_glp_resolve_gate_eval_pos(
        const llama_vocab * vocab,
        const std::vector<llama_token> & tokens,
        int32_t fallback_pos);

// Serialize FP32 tensors + string metadata into a standard binary .safetensors buffer.
std::string server_glp_serialize_safetensors(
        const std::vector<server_glp_st_tensor> & tensors,
        const std::map<std::string, std::string> & metadata);

// Fast deterministic SHA-256 fingerprint for GGUF files (first 1 MiB + last 1 MiB + file size)
// and arbitrary UTF-8 strings (e.g. chat templates).
std::string server_glp_sha256_string(const std::string & text);
std::string server_glp_file_fingerprint_sha256(const std::string & path);

// Human-readable KV cache quant string (e.g. "f16", "q8_0", "q4_0").
std::string server_glp_kv_quant_str(ggml_type type_k, ggml_type type_v);

// Detect reasoning tag pair from a Jinja chat template (e.g. ["<think>", "</think>"]).
std::vector<std::string> server_glp_detect_reasoning_tags(const std::string & chat_template);
