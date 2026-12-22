#include "server-glp.h"
#include "server-common.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace {

// Self-contained RFC 6234 SHA-256 (avoids extra link dependencies across targets).
struct sha256_ctx {
    uint32_t state[8];
    uint64_t bitlen;
    uint8_t  data[64];
    size_t   datalen;

    static inline uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32 - n)); }

    void init() {
        datalen = 0;
        bitlen  = 0;
        state[0] = 0x6a09e667u;
        state[1] = 0xbb67ae85u;
        state[2] = 0x3c6ef372u;
        state[3] = 0xa54ff53au;
        state[4] = 0x510e527fu;
        state[5] = 0x9b05688cu;
        state[6] = 0x1f83d9abu;
        state[7] = 0x5be0cd19u;
    }

    void transform() {
        static const uint32_t k[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
        };
        uint32_t m[64];
        for (int i = 0; i < 16; ++i) {
            m[i] = ((uint32_t) data[4 * i] << 24) |
                   ((uint32_t) data[4 * i + 1] << 16) |
                   ((uint32_t) data[4 * i + 2] << 8) |
                   ((uint32_t) data[4 * i + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(m[i - 15], 7) ^ rotr(m[i - 15], 18) ^ (m[i - 15] >> 3);
            const uint32_t s1 = rotr(m[i - 2], 17) ^ rotr(m[i - 2], 19) ^ (m[i - 2] >> 10);
            m[i] = m[i - 16] + s0 + m[i - 7] + s1;
        }
        uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
        uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1  = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch  = (e & f) ^ ((~e) & g);
            const uint32_t t1  = h + S1 + ch + k[i] + m[i];
            const uint32_t S0  = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2  = S0 + maj;
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        state[0] += a; state[1] += b; state[2] += c; state[3] += d;
        state[4] += e; state[5] += f; state[6] += g; state[7] += h;
    }

    void update(const uint8_t * ptr, size_t len) {
        for (size_t i = 0; i < len; ++i) {
            data[datalen++] = ptr[i];
            if (datalen == 64) {
                transform();
                bitlen += 512;
                datalen = 0;
            }
        }
    }

    std::string final_hex() {
        size_t i = datalen;
        if (datalen < 56) {
            data[i++] = 0x80;
            while (i < 56) data[i++] = 0x00;
        } else {
            data[i++] = 0x80;
            while (i < 64) data[i++] = 0x00;
            transform();
            std::memset(data, 0, 56);
        }
        bitlen += (uint64_t) datalen * 8ull;
        for (int j = 0; j < 8; ++j) {
            data[63 - j] = (uint8_t) ((bitlen >> (8 * j)) & 0xffu);
        }
        transform();
        char out[65];
        static const char hex[] = "0123456789abcdef";
        for (int w = 0; w < 8; ++w) {
            for (int b = 0; b < 4; ++b) {
                const uint8_t byte = (uint8_t) ((state[w] >> (24 - 8 * b)) & 0xffu);
                out[(w * 4 + b) * 2]     = hex[byte >> 4];
                out[(w * 4 + b) * 2 + 1] = hex[byte & 0x0fu];
            }
        }
        out[64] = '\0';
        return std::string(out, 64);
    }
};

std::string glp_layout_str(int32_t l) {
    return l == 1 ? "glp" : "llamacpp_add";
}

std::string glp_mode_str(int32_t m) {
    return m == 1 ? "project" : "add";
}

std::string glp_clamp_str(int32_t c) {
    return c == 1 ? "relu" : "none";
}

std::string glp_scope_str(int32_t s) {
    return s == 1 ? "decode_only" : "all";
}

std::string glp_stream_str(int32_t c) {
    switch (c) {
        case 0: return "mean";
        case 1: return "per_stream";
        case 2: return "concat";
        case 3: return "single";
    }
    return "single";
}

bool parse_strict_float(const std::string & s, float & out) {
    if (s.empty()) {
        return false;
    }
    char * end = nullptr;
    const float v = std::strtof(s.c_str(), &end);
    if (!end || *end != '\0' || !std::isfinite(v)) {
        return false;
    }
    out = v;
    return true;
}

bool is_whitespace_only(const std::string & s) {
    for (unsigned char c : s) {
        if (c != ' ' && c != '\t' && c != '\r' && c != '\n') {
            return false;
        }
    }
    return true;
}

} // namespace

std::string server_glp_sha256_string(const std::string & text) {
    sha256_ctx ctx;
    ctx.init();
    ctx.update(reinterpret_cast<const uint8_t *>(text.data()), text.size());
    return ctx.final_hex();
}

std::string server_glp_file_fingerprint_sha256(const std::string & path) {
    if (path.empty()) {
        return "";
    }
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        return "";
    }
    const std::streamoff sz = ifs.tellg();
    if (sz < 0) {
        return "";
    }
    const uint64_t file_size = static_cast<uint64_t>(sz);
    constexpr uint64_t kChunk = 1024ull * 1024ull;

    sha256_ctx ctx;
    ctx.init();
    uint8_t le_size[8];
    for (int i = 0; i < 8; ++i) {
        le_size[i] = static_cast<uint8_t>((file_size >> (8 * i)) & 0xffu);
    }
    ctx.update(le_size, 8);

    std::vector<uint8_t> buf(static_cast<size_t>(std::min<uint64_t>(file_size, kChunk)));
    ifs.seekg(0, std::ios::beg);
    if (!buf.empty()) {
        ifs.read(reinterpret_cast<char *>(buf.data()), static_cast<std::streamsize>(buf.size()));
        const size_t got = static_cast<size_t>(ifs.gcount());
        ctx.update(buf.data(), got);
    }
    if (file_size > kChunk) {
        const uint64_t tail_off = file_size - kChunk;
        ifs.seekg(static_cast<std::streamoff>(tail_off), std::ios::beg);
        buf.resize(static_cast<size_t>(kChunk));
        ifs.read(reinterpret_cast<char *>(buf.data()), static_cast<std::streamsize>(buf.size()));
        const size_t got = static_cast<size_t>(ifs.gcount());
        ctx.update(buf.data(), got);
    }
    return ctx.final_hex();
}

std::string server_glp_kv_quant_str(ggml_type type_k, ggml_type type_v) {
    const char * nk = ggml_type_name(type_k);
    const char * nv = ggml_type_name(type_v);
    std::string sk = nk ? nk : "f16";
    std::string sv = nv ? nv : "f16";
    auto to_lower = [](std::string s) {
        std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return (char) std::tolower(c); });
        return s;
    };
    sk = to_lower(sk);
    sv = to_lower(sv);
    return (sk == sv) ? sk : (sk + "/" + sv);
}

std::vector<std::string> server_glp_detect_reasoning_tags(const std::string & chat_template) {
    if (chat_template.find("<think>") != std::string::npos &&
        chat_template.find("</think>") != std::string::npos) {
        return {"<think>", "</think>"};
    }
    if (chat_template.find("<|channel>thought") != std::string::npos &&
        chat_template.find("<channel|>") != std::string::npos) {
        return {"<|channel>thought\n", "<channel|>"};
    }
    if (chat_template.find("<|thought|>") != std::string::npos &&
        chat_template.find("<|/thought|>") != std::string::npos) {
        return {"<|thought|>", "<|/thought|>"};
    }
    return {};
}

server_glp_entry server_glp_store::make_entry(
        const std::string & name,
        server_glp_handle_ptr handle,
        bool ephemeral) const {
    server_glp_entry e;
    e.name = name;
    e.handle = std::move(handle);
    e.is_ephemeral = ephemeral;
    llama_glp_get_info(e.handle.get(), &e.info);
    if (e.info.n_layers > 0) {
        e.layers.resize(e.info.n_layers);
        llama_glp_get_layers(e.handle.get(), e.layers.data(), e.info.n_layers);
    }
    for (uint32_t i = 0; i < e.info.n_warnings; ++i) {
        const char * w = llama_glp_get_warning(e.handle.get(), i);
        if (w && *w) {
            e.warnings.emplace_back(w);
        }
    }
    return e;
}

void server_glp_store::clear() {
    std::lock_guard<std::mutex> lock(mutex_);
    entries_.clear();
    alpha_cache_.clear();
    default_name_.clear();
    model_ = nullptr;
}

bool server_glp_store::init(
        const llama_model * model,
        const std::string & model_id,
        const common_params & params,
        const std::string & quant_sha256,
        const std::string & kv_cache_quant,
        std::string & err_out) {
    std::lock_guard<std::mutex> lock(mutex_);
    entries_.clear();
    alpha_cache_.clear();
    model_ = model;
    model_id_ = model_id;
    quant_sha256_ = quant_sha256;
    kv_cache_quant_ = kv_cache_quant;
    default_name_.clear();

    std::vector<std::pair<std::string, std::string>> to_load;

    if (!params.control_vector_dir.empty()) {
        std::error_code ec;
        std::filesystem::path dir(params.control_vector_dir);
        if (!std::filesystem::exists(dir, ec) || !std::filesystem::is_directory(dir, ec)) {
            err_out = "control-vector-dir does not exist or is not a directory: " + params.control_vector_dir;
            return false;
        }
        std::vector<std::filesystem::path> files;
        for (const auto & ent : std::filesystem::directory_iterator(dir, ec)) {
            if (!ent.is_regular_file(ec)) {
                continue;
            }
            std::string ext = ent.path().extension().string();
            std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return (char) std::tolower(c); });
            if (ext == ".glp" || ext == ".gglp" || ext == ".gguf") {
                files.push_back(ent.path());
            }
        }
        std::sort(files.begin(), files.end());
        for (const auto & p : files) {
            to_load.emplace_back(p.stem().string(), p.string());
        }
    }

    for (const auto & kv : params.glp_vectors) {
        to_load.push_back(kv);
    }

    for (const auto & [name, path] : to_load) {
        char err_buf[512] = {};
        llama_glp_vector_handle * raw = llama_glp_load_file(model_, path.c_str(), err_buf, sizeof(err_buf));
        if (!raw) {
            err_out = "failed to load control vector '" + name + "' from '" + path + "': " + err_buf;
            return false;
        }
        server_glp_handle_ptr handle(raw, server_glp_handle_deleter{});
        server_glp_entry entry = make_entry(name, std::move(handle), /*ephemeral=*/false);
        for (const auto & w : entry.warnings) {
            SRV_WRN("control vector '%s' warning: %s\n", name.c_str(), w.c_str());
        }
        SRV_INF("registered control vector '%s' (layout=%s, spec_version=%u, mode=%s, rank=%u, layers=%zu, alpha=%.4f, digest=%.12s)\n",
                name.c_str(),
                glp_layout_str(entry.info.layout).c_str(),
                entry.info.spec_version,
                glp_mode_str(entry.info.mode).c_str(),
                entry.info.rank,
                entry.layers.size(),
                entry.info.alpha_default,
                entry.info.runtime_digest);
        entries_[name] = std::move(entry);
    }

    if (!params.default_control_vector.empty()) {
        if (entries_.find(params.default_control_vector) == entries_.end()) {
            err_out = "--default-control-vector '" + params.default_control_vector + "' is not registered";
            return false;
        }
        default_name_ = params.default_control_vector;
        SRV_INF("default control vector preset set to '%s'\n", default_name_.c_str());
    }

    return true;
}

bool server_glp_store::register_bytes(
        const std::string & name,
        const uint8_t * data,
        size_t nbytes,
        bool ephemeral,
        server_glp_entry & out_entry,
        std::string & err_out) {
    if (name.empty()) {
        err_out = "control vector name must not be empty";
        return false;
    }
    if (name == "stock" || name.find('@') != std::string::npos || name.find(':') != std::string::npos) {
        err_out = "control vector name must not be 'stock' or contain '@' or ':'";
        return false;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    if (!model_) {
        err_out = "model not loaded";
        return false;
    }
    char err_buf[512] = {};
    llama_glp_vector_handle * raw = llama_glp_load_bytes(model_, data, nbytes, err_buf, sizeof(err_buf));
    if (!raw) {
        err_out = err_buf[0] ? std::string(err_buf) : "invalid GLP control vector";
        return false;
    }
    server_glp_handle_ptr handle(raw, server_glp_handle_deleter{});
    server_glp_entry entry = make_entry(name, std::move(handle), ephemeral);

    // Clear any cached alpha overrides for this base name
    const std::string prefix = name + ":";
    for (auto it = alpha_cache_.begin(); it != alpha_cache_.end();) {
        if (it->first.rfind(prefix, 0) == 0) {
            it = alpha_cache_.erase(it);
        } else {
            ++it;
        }
    }

    entries_[name] = entry;
    out_entry = std::move(entry);
    return true;
}

bool server_glp_store::remove(const std::string & name) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = entries_.find(name);
    if (it == entries_.end()) {
        return false;
    }
    entries_.erase(it);
    const std::string prefix = name + ":";
    for (auto ait = alpha_cache_.begin(); ait != alpha_cache_.end();) {
        if (ait->first.rfind(prefix, 0) == 0) {
            ait = alpha_cache_.erase(ait);
        } else {
            ++ait;
        }
    }
    if (default_name_ == name) {
        default_name_.clear();
    }
    return true;
}

std::string server_glp_store::default_name() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return default_name_;
}

json server_glp_store::list_json(const std::string & model_id) const {
    std::lock_guard<std::mutex> lock(mutex_);
    json arr = json::array();
    for (const auto & [name, e] : entries_) {
        json warnings = json::array();
        for (const auto & w : e.warnings) {
            warnings.push_back(w);
        }
        json layers = json::array();
        for (int32_t l : e.layers) {
            layers.push_back(l);
        }
        json item = {
            {"name",                 e.name},
            {"model_alias",          model_id.empty() ? e.name : (model_id + "@" + e.name)},
            {"layout",               glp_layout_str(e.info.layout)},
            {"mode",                 glp_mode_str(e.info.mode)},
            {"spec_version",         e.info.spec_version},
            {"rank",                 e.info.rank},
            {"hook_point",           std::string(e.info.hook_point)},
            {"stream_convention",    glp_stream_str(e.info.stream_convention)},
            {"clamp",                glp_clamp_str(e.info.clamp)},
            {"apply_scope",          glp_scope_str(e.info.apply_scope)},
            {"preserve_norm",        e.info.preserve_norm},
            {"oblique",              e.info.oblique},
            {"has_gate",             e.info.has_gate},
            {"alpha_default",        e.info.alpha_default},
            {"layers",               layers},
            {"content_sha256",       std::string(e.info.content_sha256)},
            {"runtime_digest",       std::string(e.info.runtime_digest)},
            {"provenance_warnings",  warnings},
        };
        arr.push_back(std::move(item));
    }
    return json{
        {"default_control_vector", default_name_.empty() ? json(nullptr) : json(default_name_)},
        {"control_vectors",        arr},
    };
}

std::vector<std::string> server_glp_store::model_aliases_for_listing(const std::string & base_model) const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<std::string> out;
    if (base_model.empty()) {
        return out;
    }
    if (!default_name_.empty()) {
        out.push_back(base_model + "@stock");
    }
    for (const auto & [name, e] : entries_) {
        if (!e.is_ephemeral) {
            out.push_back(base_model + "@" + name);
        }
    }
    return out;
}

bool server_glp_store::lookup_spec_locked(
        const std::string & spec,
        server_glp_handle_ptr & out_vec,
        std::string & out_digest,
        int & out_http_status,
        std::string & out_err) const {
    if (spec.empty()) {
        out_http_status = 400;
        out_err = "control_vector name must not be empty";
        return false;
    }

    // 1. Exact match first
    auto it = entries_.find(spec);
    if (it != entries_.end()) {
        out_vec    = it->second.handle;
        out_digest = std::string(it->second.info.runtime_digest);
        return true;
    }

    // 2. Check <name>:<alpha> override
    const size_t colon = spec.rfind(':');
    if (colon != std::string::npos && colon > 0 && colon + 1 < spec.size()) {
        const std::string base = spec.substr(0, colon);
        const std::string alpha_str = spec.substr(colon + 1);
        float alpha = 0.0f;
        if (parse_strict_float(alpha_str, alpha)) {
            auto bit = entries_.find(base);
            if (bit == entries_.end()) {
                out_http_status = 404;
                out_err = "unknown control_vector '" + base + "'";
                return false;
            }
            // Cache key normalized by exact float bits
            char key_buf[64];
            std::snprintf(key_buf, sizeof(key_buf), "%.9g", (double) alpha);
            const std::string cache_key = base + ":" + key_buf;
            auto cit = alpha_cache_.find(cache_key);
            if (cit != alpha_cache_.end()) {
                out_vec = cit->second;
            } else {
                char err_buf[256] = {};
                llama_glp_vector_handle * cloned = llama_glp_clone_alpha(model_, bit->second.handle.get(), alpha, err_buf, sizeof(err_buf));
                if (!cloned) {
                    out_http_status = 400;
                    out_err = err_buf[0] ? std::string(err_buf) : "failed to apply alpha override";
                    return false;
                }
                out_vec = server_glp_handle_ptr(cloned, server_glp_handle_deleter{});
                alpha_cache_[cache_key] = out_vec;
            }
            llama_glp_info info = {};
            llama_glp_get_info(out_vec.get(), &info);
            out_digest = std::string(info.runtime_digest);
            return true;
        }
    }

    out_http_status = 404;
    out_err = "unknown control_vector '" + spec + "'";
    return false;
}

bool server_glp_store::resolve_tier1(
        const json & req_body,
        server_glp_handle_ptr & out_vec,
        std::string & out_digest,
        int & out_http_status,
        std::string & out_err) const {
    out_vec.reset();
    out_digest.clear();
    out_http_status = 200;
    out_err.clear();

    // Extract optional @<alias> suffix from req_body["model"]
    std::string alias_spec;
    if (req_body.contains("model") && req_body.at("model").is_string()) {
        const std::string model_field = req_body.at("model").get<std::string>();
        const size_t at_pos = model_field.rfind('@');
        if (at_pos != std::string::npos) {
            alias_spec = model_field.substr(at_pos + 1);
            if (alias_spec.empty()) {
                out_http_status = 400;
                out_err = "empty control vector alias after '@' in model field";
                return false;
            }
        }
    }

    std::lock_guard<std::mutex> lock(mutex_);

    if (req_body.contains("control_vector")) {
        const json & cv = req_body.at("control_vector");
        if (cv.is_null()) {
            // Explicit null always forces unmodified stock (overrides @alias and default preset)
            return true;
        }
        if (!cv.is_string()) {
            out_http_status = 400;
            out_err = "'control_vector' must be a string or null";
            return false;
        }
        const std::string cv_spec = cv.get<std::string>();
        if (!alias_spec.empty()) {
            if (alias_spec == "stock" || alias_spec != cv_spec) {
                out_http_status = 400;
                out_err = "conflicting model alias '@" + alias_spec + "' and control_vector '" + cv_spec + "'";
                return false;
            }
        }
        return lookup_spec_locked(cv_spec, out_vec, out_digest, out_http_status, out_err);
    }

    // "control_vector" omitted from request body
    if (!alias_spec.empty()) {
        if (alias_spec == "stock") {
            return true;
        }
        return lookup_spec_locked(alias_spec, out_vec, out_digest, out_http_status, out_err);
    }

    if (!default_name_.empty()) {
        return lookup_spec_locked(default_name_, out_vec, out_digest, out_http_status, out_err);
    }

    return true;
}

bool server_glp_store::resolve_tier2(
        const json & req_body,
        server_glp_handle_ptr & out_vec,
        std::string & out_digest,
        int & out_http_status,
        std::string & out_err) const {
    out_vec.reset();
    out_digest.clear();
    out_http_status = 200;
    out_err.clear();

    if (!req_body.contains("control_vector") || req_body.at("control_vector").is_null()) {
        // Tier 2 NEVER inherits default_control_vector
        return true;
    }
    const json & cv = req_body.at("control_vector");
    if (!cv.is_string()) {
        out_http_status = 400;
        out_err = "'control_vector' must be a string or null";
        return false;
    }

    std::lock_guard<std::mutex> lock(mutex_);
    return lookup_spec_locked(cv.get<std::string>(), out_vec, out_digest, out_http_status, out_err);
}

int32_t server_glp_resolve_gate_eval_pos(
        const llama_vocab * vocab,
        const std::vector<llama_token> & tokens,
        int32_t fallback_pos) {
    if (!vocab || tokens.size() <= 1) {
        return std::max<int32_t>(0, fallback_pos);
    }

    // Reconstruct prompt text while recording cumulative byte offsets per token
    std::string full_text;
    std::vector<size_t> tok_end_offsets;
    tok_end_offsets.reserve(tokens.size());
    for (llama_token tok : tokens) {
        full_text += common_token_to_piece(vocab, tok, /*special=*/true);
        tok_end_offsets.push_back(full_text.size());
    }

    // Check known reasoning tag pairs (standard <think>...</think> and Gemma-4 <|channel>thought...<channel|>)
    struct tag_pair { const char * open; const char * close; };
    static const tag_pair kPairs[] = {
        { "<think>", "</think>" },
        { "<|channel>thought", "<channel|>" },
        { "<|thought|>", "<|/thought|>" },
    };

    for (const auto & pair : kPairs) {
        const size_t open_len  = std::strlen(pair.open);
        const size_t close_len = std::strlen(pair.close);
        const size_t close_idx = full_text.rfind(pair.close);
        if (close_idx == std::string::npos) {
            continue;
        }
        const size_t open_idx = full_text.rfind(pair.open, close_idx);
        if (open_idx == std::string::npos) {
            continue;
        }
        // Only anchor if nothing substantial follows the closing tag
        const std::string tail = full_text.substr(close_idx + close_len);
        if (!is_whitespace_only(tail)) {
            continue;
        }
        // Empty no_think block (<think>\n\n</think>\n\n): keep at T - 1
        const std::string inner = full_text.substr(open_idx + open_len, close_idx - (open_idx + open_len));
        if (is_whitespace_only(inner)) {
            continue;
        }
        // Target byte offset: right after opening tag (+ optional single '\n')
        size_t target_byte = open_idx + open_len;
        if (target_byte < full_text.size() && full_text[target_byte] == '\n') {
            target_byte += 1;
        }
        // Find the token index whose cumulative byte end >= target_byte
        for (size_t idx = 0; idx < tok_end_offsets.size(); ++idx) {
            if (tok_end_offsets[idx] >= target_byte) {
                if ((int32_t) idx < (int32_t) tokens.size() - 1) {
                    return (int32_t) idx;
                }
                break;
            }
        }
    }

    return std::max<int32_t>(0, fallback_pos);
}

std::string server_glp_serialize_safetensors(
        const std::vector<server_glp_st_tensor> & tensors,
        const std::map<std::string, std::string> & metadata) {
    json header = json::object();
    if (!metadata.empty()) {
        json meta = json::object();
        for (const auto & [k, v] : metadata) {
            meta[k] = v;
        }
        header["__metadata__"] = std::move(meta);
    }

    uint64_t offset = 0;
    for (const auto & t : tensors) {
        const uint64_t nbytes = static_cast<uint64_t>(t.data.size()) * sizeof(float);
        json shape = json::array();
        for (int64_t d : t.shape) {
            shape.push_back(d);
        }
        header[t.name] = json{
            {"dtype",        "F32"},
            {"shape",        shape},
            {"data_offsets", json::array({offset, offset + nbytes})},
        };
        offset += nbytes;
    }

    const std::string header_str = header.dump();
    const uint64_t header_len = static_cast<uint64_t>(header_str.size());

    std::string out;
    out.resize(8 + header_str.size() + static_cast<size_t>(offset));
    for (int i = 0; i < 8; ++i) {
        out[i] = static_cast<char>((header_len >> (8 * i)) & 0xffu);
    }
    std::memcpy(&out[8], header_str.data(), header_str.size());

    size_t write_pos = 8 + header_str.size();
    for (const auto & t : tensors) {
        const size_t nbytes = t.data.size() * sizeof(float);
        if (nbytes > 0) {
            std::memcpy(&out[write_pos], t.data.data(), nbytes);
            write_pos += nbytes;
        }
    }
    return out;
}
