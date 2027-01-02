#include "llama-glp.h"

#include "llama-batch.h"
#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-model.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <set>
#include <sstream>

namespace {

// ---------------------------------------------------------------------------
// Self-contained RFC 6234 SHA-256 (zero external dependencies)
// ---------------------------------------------------------------------------
class Sha256 {
public:
    Sha256() { reset(); }

    void reset() {
        h_[0] = 0x6a09e667u; h_[1] = 0xbb67ae85u; h_[2] = 0x3c6ef372u; h_[3] = 0xa54ff53au;
        h_[4] = 0x510e527fu; h_[5] = 0x9b05688cu; h_[6] = 0x1f83d9abu; h_[7] = 0x5be0cd19u;
        len_ = 0;
        buf_len_ = 0;
    }

    void update(const void * data, size_t n) {
        const auto * p = static_cast<const uint8_t *>(data);
        len_ += static_cast<uint64_t>(n) * 8u;
        while (n > 0) {
            const size_t take = std::min(n, size_t(64) - buf_len_);
            std::memcpy(buf_ + buf_len_, p, take);
            buf_len_ += take;
            p += take;
            n -= take;
            if (buf_len_ == 64) {
                compress(buf_);
                buf_len_ = 0;
            }
        }
    }

    void update_str(const std::string & s) {
        update(s.data(), s.size());
    }

    void update_u32_le(uint32_t v) {
        uint8_t b[4] = {
            uint8_t(v & 0xffu), uint8_t((v >> 8) & 0xffu),
            uint8_t((v >> 16) & 0xffu), uint8_t((v >> 24) & 0xffu)
        };
        update(b, 4);
    }

    void update_f32_le(float v) {
        uint32_t u = 0;
        std::memcpy(&u, &v, 4);
        update_u32_le(u);
    }

    std::string final_hex() {
        buf_[buf_len_++] = 0x80u;
        if (buf_len_ > 56) {
            while (buf_len_ < 64) buf_[buf_len_++] = 0;
            compress(buf_);
            buf_len_ = 0;
        }
        while (buf_len_ < 56) buf_[buf_len_++] = 0;
        for (int i = 7; i >= 0; --i) {
            buf_[buf_len_++] = uint8_t((len_ >> (i * 8)) & 0xffu);
        }
        compress(buf_);

        static const char * hex = "0123456789abcdef";
        std::string out(64, '0');
        for (int i = 0; i < 8; ++i) {
            for (int j = 0; j < 8; ++j) {
                out[i * 8 + j] = hex[(h_[i] >> ((7 - j) * 4)) & 0xfu];
            }
        }
        return out;
    }

private:
    static uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }

    void compress(const uint8_t block[64]) {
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
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (uint32_t(block[i * 4]) << 24) | (uint32_t(block[i * 4 + 1]) << 16) |
                   (uint32_t(block[i * 4 + 2]) << 8) | uint32_t(block[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3];
        uint32_t e = h_[4], f = h_[5], g = h_[6], h = h_[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = h + S1 + ch + k[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h_[0] += a; h_[1] += b; h_[2] += c; h_[3] += d;
        h_[4] += e; h_[5] += f; h_[6] += g; h_[7] += h;
    }

    uint32_t h_[8];
    uint64_t len_ = 0;
    uint8_t  buf_[64] = {};
    size_t   buf_len_ = 0;
};

// ---------------------------------------------------------------------------
// Strict in-memory GGUF v2/v3 parser (zero temp files, exact type checking)
// ---------------------------------------------------------------------------
enum GgufValType : uint32_t {
    GT_UINT8   = 0,
    GT_INT8    = 1,
    GT_UINT16  = 2,
    GT_INT16   = 3,
    GT_UINT32  = 4,
    GT_INT32   = 5,
    GT_FLOAT32 = 6,
    GT_BOOL    = 7,
    GT_STRING  = 8,
    GT_ARRAY   = 9,
    GT_UINT64  = 10,
    GT_INT64   = 11,
    GT_FLOAT64 = 12,
};

struct GgufKv {
    GgufValType type = GT_UINT32;
    uint64_t    u64  = 0;
    int64_t     i64  = 0;
    double      f64  = 0.0;
    bool        b    = false;
    std::string str;
};

struct GgufTensor {
    std::string           name;
    std::vector<uint64_t> dims;
    uint32_t              ggml_type = 0;
    uint64_t              offset    = 0;
    const uint8_t       * data      = nullptr;
    size_t                nbytes    = 0;
};

struct GgufMem {
    std::unordered_map<std::string, GgufKv> kvs;
    std::vector<GgufTensor>                 tensors;

    const GgufKv * find(const std::string & k) const {
        auto it = kvs.find(k);
        return it == kvs.end() ? nullptr : &it->second;
    }
};

struct ByteReader {
    const uint8_t * ptr = nullptr;
    size_t          len = 0;
    size_t          pos = 0;

    bool read_bytes(void * dst, size_t n) {
        if (n > len || pos > len - n) return false;
        std::memcpy(dst, ptr + pos, n);
        pos += n;
        return true;
    }

    template <typename T>
    bool read_le(T & out) {
        return read_bytes(&out, sizeof(T));
    }

    bool read_str(std::string & out) {
        uint64_t n = 0;
        if (!read_le(n) || n > len - pos || n > (64u << 20)) return false;
        out.assign(reinterpret_cast<const char *>(ptr + pos), static_cast<size_t>(n));
        pos += static_cast<size_t>(n);
        return true;
    }

    bool skip_val(uint32_t t, GgufKv * out) {
        if (out) out->type = static_cast<GgufValType>(t);
        switch (t) {
            case GT_UINT8:   { uint8_t  v; if (!read_le(v)) return false; if (out) { out->u64 = v; out->i64 = v; out->f64 = v; } return true; }
            case GT_INT8:    { int8_t   v; if (!read_le(v)) return false; if (out) { out->i64 = v; out->f64 = v; } return true; }
            case GT_UINT16:  { uint16_t v; if (!read_le(v)) return false; if (out) { out->u64 = v; out->i64 = v; out->f64 = v; } return true; }
            case GT_INT16:   { int16_t  v; if (!read_le(v)) return false; if (out) { out->i64 = v; out->f64 = v; } return true; }
            case GT_UINT32:  { uint32_t v; if (!read_le(v)) return false; if (out) { out->u64 = v; out->i64 = v; out->f64 = v; } return true; }
            case GT_INT32:   { int32_t  v; if (!read_le(v)) return false; if (out) { out->i64 = v; out->f64 = v; } return true; }
            case GT_UINT64:  { uint64_t v; if (!read_le(v)) return false; if (out) { out->u64 = v; out->i64 = (int64_t) v; out->f64 = (double) v; } return true; }
            case GT_INT64:   { int64_t  v; if (!read_le(v)) return false; if (out) { out->i64 = v; out->f64 = (double) v; } return true; }
            case GT_FLOAT32: { float    v; if (!read_le(v)) return false; if (out) { out->f64 = v; } return true; }
            case GT_FLOAT64: { double   v; if (!read_le(v)) return false; if (out) { out->f64 = v; } return true; }
            case GT_BOOL:    { uint8_t  v; if (!read_le(v)) return false; if (out) { out->b = (v != 0); out->u64 = v; } return true; }
            case GT_STRING:  { std::string s; if (!read_str(s)) return false; if (out) { out->str = std::move(s); } return true; }
            case GT_ARRAY: {
                uint32_t elem_t = 0;
                uint64_t count  = 0;
                if (!read_le(elem_t) || !read_le(count)) return false;
                if (count > (16u << 20)) return false;
                for (uint64_t i = 0; i < count; ++i) {
                    if (!skip_val(elem_t, nullptr)) return false;
                }
                return true;
            }
            default:
                return false;
        }
    }
};

bool parse_gguf_mem(const uint8_t * data, size_t size, GgufMem & out, std::string & err) {
    if (!data || size < 24) {
        err = "GGUF buffer too small";
        return false;
    }
    ByteReader r{ data, size, 0 };
    uint8_t magic[4] = {};
    if (!r.read_bytes(magic, 4) || std::memcmp(magic, "GGUF", 4) != 0) {
        err = "Invalid GGUF magic header";
        return false;
    }
    uint32_t version = 0;
    uint64_t n_tensors = 0;
    uint64_t n_kv = 0;
    if (!r.read_le(version) || (version != 2 && version != 3)) {
        err = "Unsupported GGUF container version";
        return false;
    }
    if (!r.read_le(n_tensors) || !r.read_le(n_kv)) {
        err = "Truncated GGUF header";
        return false;
    }
    if (n_tensors > 100000 || n_kv > 100000) {
        err = "Unreasonable GGUF tensor/KV count";
        return false;
    }

    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key;
        uint32_t vtype = 0;
        if (!r.read_str(key) || !r.read_le(vtype)) {
            err = "Truncated GGUF metadata key";
            return false;
        }
        GgufKv kv;
        if (!r.skip_val(vtype, &kv)) {
            err = "Invalid or truncated GGUF metadata value for '" + key + "'";
            return false;
        }
        out.kvs[std::move(key)] = std::move(kv);
    }

    uint64_t alignment = 32;
    if (const auto * akv = out.find("general.alignment")) {
        if (akv->type == GT_UINT32 || akv->type == GT_UINT64) {
            if (akv->u64 > 0 && (akv->u64 & (akv->u64 - 1)) == 0) {
                alignment = akv->u64;
            }
        }
    }

    out.tensors.reserve(static_cast<size_t>(n_tensors));
    for (uint64_t i = 0; i < n_tensors; ++i) {
        GgufTensor t;
        uint32_t n_dims = 0;
        if (!r.read_str(t.name) || !r.read_le(n_dims) || n_dims > 4) {
            err = "Truncated GGUF tensor descriptor";
            return false;
        }
        t.dims.resize(n_dims);
        for (uint32_t d = 0; d < n_dims; ++d) {
            if (!r.read_le(t.dims[d])) {
                err = "Truncated GGUF tensor dims";
                return false;
            }
        }
        if (!r.read_le(t.ggml_type) || !r.read_le(t.offset)) {
            err = "Truncated GGUF tensor type/offset";
            return false;
        }
        out.tensors.push_back(std::move(t));
    }

    const size_t data_start = (r.pos + static_cast<size_t>(alignment) - 1) & ~(static_cast<size_t>(alignment) - 1);
    if (data_start > size) {
        err = "GGUF data section extends past end of buffer";
        return false;
    }

    for (auto & t : out.tensors) {
        uint64_t nelem = 1;
        for (uint64_t d : t.dims) {
            if (d == 0 || nelem > (std::numeric_limits<uint64_t>::max() / d)) {
                err = "Invalid tensor dimensions for '" + t.name + "'";
                return false;
            }
            nelem *= d;
        }
        // Only F32 is valid for GLP tensors, but compute byte length safely for F32/F16/etc.
        size_t elem_bytes = (t.ggml_type == GGML_TYPE_F32) ? 4 : (t.ggml_type == GGML_TYPE_F16 || t.ggml_type == GGML_TYPE_BF16 ? 2 : 0);
        if (elem_bytes > 0) {
            const uint64_t nb = nelem * elem_bytes;
            if (t.offset > size - data_start || nb > size - data_start - t.offset) {
                err = "Tensor '" + t.name + "' extends past end of file";
                return false;
            }
            t.data   = data + data_start + static_cast<size_t>(t.offset);
            t.nbytes = static_cast<size_t>(nb);
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// Parsing helpers
// ---------------------------------------------------------------------------
std::string trim(const std::string & s) {
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

std::string to_lower(std::string s) {
    for (char & c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

bool is_unsigned_kv(const GgufKv & kv, uint64_t & out) {
    if (kv.type == GT_UINT8 || kv.type == GT_UINT16 || kv.type == GT_UINT32 || kv.type == GT_UINT64) {
        out = kv.u64;
        return true;
    }
    if ((kv.type == GT_INT8 || kv.type == GT_INT16 || kv.type == GT_INT32 || kv.type == GT_INT64) && kv.i64 >= 0) {
        out = static_cast<uint64_t>(kv.i64);
        return true;
    }
    return false;
}

bool is_numeric_kv(const GgufKv & kv, double & out) {
    switch (kv.type) {
        case GT_UINT8: case GT_INT8: case GT_UINT16: case GT_INT16:
        case GT_UINT32: case GT_INT32: case GT_UINT64: case GT_INT64:
        case GT_FLOAT32: case GT_FLOAT64:
            out = kv.f64;
            return true;
        default:
            return false;
    }
}

bool is_lenient_bool_kv(const GgufKv & kv, bool & out) {
    if (kv.type == GT_BOOL) { out = kv.b; return true; }
    if (kv.type == GT_UINT8 || kv.type == GT_UINT32) { out = (kv.u64 != 0); return true; }
    return false;
}

bool parse_strict_uint(const std::string & s, uint32_t & out) {
    if (s.empty()) return false;
    uint64_t v = 0;
    for (char c : s) {
        if (c < '0' || c > '9') return false;
        v = v * 10u + uint64_t(c - '0');
        if (v > 1000000u) return false;
    }
    out = static_cast<uint32_t>(v);
    return true;
}

bool parse_strict_double(const std::string & s, double & out) {
    const std::string t = trim(s);
    if (t.empty()) return false;
    char * endp = nullptr;
    out = std::strtod(t.c_str(), &endp);
    if (!endp || *endp != '\0' || !std::isfinite(out)) return false;
    return true;
}

// Parse "<prefix><L>" (dir=0) or "<prefix><L>.<j>" (dir=j)
// Returns: 0 = prefix did not match, 1 = parsed ok, -1 = malformed
int parse_indexed_tensor_name(const std::string & name, const char * prefix, uint32_t & layer, uint32_t & dir) {
    const size_t plen = std::strlen(prefix);
    if (name.size() < plen || name.compare(0, plen, prefix) != 0) return 0;
    const std::string tail = name.substr(plen);
    if (tail.empty()) return -1;
    const size_t dot = tail.find('.');
    if (dot == std::string::npos) {
        if (!parse_strict_uint(tail, layer)) return -1;
        dir = 0;
        return 1;
    }
    if (tail.find('.', dot + 1) != std::string::npos) return -1;
    if (!parse_strict_uint(tail.substr(0, dot), layer)) return -1;
    if (!parse_strict_uint(tail.substr(dot + 1), dir)) return -1;
    return 1;
}

bool parse_layer_float_map(
        const std::string & raw,
        const std::string & key_name,
        std::map<uint32_t, double> & out,
        std::string & err) {
    std::stringstream ss(raw);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        tok = trim(tok);
        if (tok.empty()) continue;
        const size_t col = tok.find(':');
        if (col == std::string::npos) {
            err = key_name + ": expected L:val entry, got '" + tok + "'";
            return false;
        }
        uint32_t lid = 0;
        double val = 0.0;
        if (!parse_strict_uint(trim(tok.substr(0, col)), lid) ||
            !parse_strict_double(tok.substr(col + 1), val)) {
            err = key_name + ": malformed entry '" + tok + "'";
            return false;
        }
        out[lid] = val;
    }
    return true;
}

struct IndexedFloat {
    uint32_t layer = 0;
    uint32_t dir   = 0;
    double   val   = 0.0;
};

bool parse_indexed_float_map(
        const std::string & raw,
        uint32_t rank,
        const std::string & key_name,
        bool require_positive,
        std::vector<IndexedFloat> & out,
        std::string & err) {
    std::stringstream ss(raw);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        tok = trim(tok);
        if (tok.empty()) continue;
        const size_t col = tok.find(':');
        if (col == std::string::npos) {
            err = key_name + ": expected L[.j]:val entry, got '" + tok + "'";
            return false;
        }
        const std::string lhs = trim(tok.substr(0, col));
        const std::string rhs = trim(tok.substr(col + 1));
        uint32_t lid = 0;
        uint32_t did = 0;
        const size_t dot = lhs.find('.');
        if (dot == std::string::npos) {
            if (rank > 1) {
                err = key_name + ": rank > 1 requires explicit L.j:val key, got '" + lhs + "'";
                return false;
            }
            if (!parse_strict_uint(lhs, lid)) {
                err = key_name + ": invalid layer index '" + lhs + "'";
                return false;
            }
            did = 0;
        } else {
            if (!parse_strict_uint(lhs.substr(0, dot), lid) ||
                !parse_strict_uint(lhs.substr(dot + 1), did)) {
                err = key_name + ": invalid L.j index '" + lhs + "'";
                return false;
            }
            if (did >= rank) {
                err = key_name + ": direction index " + std::to_string(did) + " >= rank " + std::to_string(rank);
                return false;
            }
        }
        double val = 0.0;
        if (!parse_strict_double(rhs, val)) {
            err = key_name + ": non-finite value in '" + tok + "'";
            return false;
        }
        if (require_positive && val <= 0.0) {
            err = key_name + ": value must be > 0 in '" + tok + "'";
            return false;
        }
        out.push_back({ lid, did, val });
    }
    return true;
}

bool verify_full_rank_coverage(
        const std::vector<IndexedFloat> & entries,
        uint32_t rank,
        const std::string & key_name,
        std::string & err) {
    if (rank <= 1 || entries.empty()) return true;
    std::map<uint32_t, std::set<uint32_t>> by_layer;
    for (const auto & e : entries) {
        by_layer[e.layer].insert(e.dir);
    }
    for (const auto & [lid, dirs] : by_layer) {
        if (dirs.size() != rank) {
            err = key_name + ": layer " + std::to_string(lid) + " must cover all direction indices 0.." + std::to_string(rank - 1);
            return false;
        }
    }
    return true;
}

struct RawTensorEntry {
    uint32_t           layer = 0;
    uint32_t           dir   = 0;
    const uint8_t    * raw   = nullptr;
    size_t             nbytes = 0;
    std::vector<float> vals;
};

// Graph input: per-token float mask [1, T] for mixed decode_only ubatches (supports cropped last layer)
class llm_graph_input_glp_mask : public llm_graph_input_i {
public:
    llm_graph_input_glp_mask(ggml_tensor * t, std::vector<float> mask_vals)
        : t_mask(t), vals(std::move(mask_vals)) {}

    void set_input(const llama_ubatch * /*ubatch*/) override {
        if (!t_mask || vals.empty()) return;
        ggml_backend_tensor_set(t_mask, vals.data(), 0, vals.size() * sizeof(float));
    }

private:
    ggml_tensor      * t_mask = nullptr;
    std::vector<float> vals;
};

// Map local row indices [0..T-1] of `cur` to global positions (handling last-layer inp_out_ids cropping)
std::vector<int32_t> active_row_positions(const llama_ubatch & ubatch, int64_t T) {
    std::vector<int32_t> out;
    if (!ubatch.pos || T <= 0) return out;
    if (T == static_cast<int64_t>(ubatch.n_tokens)) {
        out.resize(static_cast<size_t>(T));
        for (int64_t i = 0; i < T; ++i) out[static_cast<size_t>(i)] = static_cast<int32_t>(ubatch.pos[i]);
        return out;
    }
    if (ubatch.output) {
        out.reserve(static_cast<size_t>(T));
        for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
            if (ubatch.output[i]) {
                out.push_back(static_cast<int32_t>(ubatch.pos[i]));
            }
        }
    }
    return out;
}

// Graph input: I32 local row indices [n_cap] for post-apply activation capture
class llm_graph_input_glp_cap_rows : public llm_graph_input_i {
public:
    llm_graph_input_glp_cap_rows(ggml_tensor * t, std::vector<int32_t> rows)
        : t_rows(t), local_rows(std::move(rows)) {}

    void set_input(const llama_ubatch * /*ubatch*/) override {
        if (!t_rows || local_rows.empty()) return;
        ggml_backend_tensor_set(t_rows, local_rows.data(), 0, local_rows.size() * sizeof(int32_t));
    }

private:
    ggml_tensor        * t_rows = nullptr;
    std::vector<int32_t> local_rows;
};

} // namespace

// ---------------------------------------------------------------------------
// Public utilities
// ---------------------------------------------------------------------------

std::string llama_glp_sha256_hex(const uint8_t * data, size_t len) {
    Sha256 h;
    if (data && len > 0) h.update(data, len);
    return h.final_hex();
}

const llama_glp_layer * llama_glp_vector::find_layer(int32_t layer_id) const {
    auto it = std::lower_bound(
            layers.begin(), layers.end(), layer_id,
            [](const llama_glp_layer & l, int32_t id) { return l.layer_id < id; });
    if (it != layers.end() && it->layer_id == layer_id) {
        return &(*it);
    }
    return nullptr;
}

bool llama_capture_plan::wants_layer(int32_t il) const {
    if (!active || layers.empty() || global_positions.empty()) return false;
    return std::binary_search(layers.begin(), layers.end(), il);
}

bool llama_capture_plan::wants_site_layer(llama_glp_hook_site site, int32_t il) const {
    const uint32_t bit = 1u << static_cast<uint32_t>(site);
    if ((site_mask & bit) == 0u) return false;
    return wants_layer(il);
}

void llama_glp_vector::recompute_runtime_digest() {
    Sha256 h;
    h.update_str("cvec-runtime-v1");
    h.update("\0", 1);
    h.update_str(content_sha256);
    h.update("\0", 1);
    h.update_u32_le(static_cast<uint32_t>(layout));
    h.update_u32_le(static_cast<uint32_t>(mode));
    h.update_str(hook_point);
    h.update_u32_le(static_cast<uint32_t>(stream_convention));
    h.update_u32_le(static_cast<uint32_t>(clamp));
    h.update_u32_le(static_cast<uint32_t>(apply_scope));
    h.update_u32_le(rank);
    h.update_u32_le(width);
    h.update_f32_le(alpha_default);
    h.update_f32_le(clamp_tau);
    h.update_u32_le(preserve_norm ? 1u : 0u);
    h.update_u32_le(oblique ? 1u : 0u);
    h.update_u32_le(is_noop ? 1u : 0u);

    for (const auto & l : layers) {
        h.update_u32_le(static_cast<uint32_t>(l.layer_id));
        h.update_f32_le(l.tau);
        h.update_u32_le(l.probes.empty() ? 0u : 1u);
        h.update_u32_le(l.biases.empty() ? 0u : 1u);
        for (float a : l.alphas) h.update_f32_le(a);
        for (float b : l.biases) h.update_f32_le(b);
        for (float p : l.probes) h.update_f32_le(p);
        if (l.knee != 0.0f || !l.mod_vec.empty()) {
            h.update_str("v6l");
            h.update_f32_le(l.knee);
            h.update_f32_le(l.mod_bias);
            for (float mv : l.mod_vec) h.update_f32_le(mv);
        }
    }
    if (has_gate || mod_beta != 1.0f) {
        h.update_str("v6g");
        h.update_u32_le(has_gate ? 1u : 0u);
        h.update_u32_le(static_cast<uint32_t>(gate_layer));
        h.update_f32_le(gate_bias);
        h.update_f32_le(gate_beta);
        h.update_f32_le(gate_floor);
        h.update_f32_le(gate_ceil);
        h.update_f32_le(mod_beta);
        for (float gv : gate_vec) h.update_f32_le(gv);
    }
    runtime_digest = h.final_hex();
}

bool llama_glp_vector::upload_device_tensors(const llama_model & model, std::string & err_out) {
    ctxs.clear();
    bufs.clear();
    t_gate = nullptr;
    for (auto & l : layers) {
        l.t_V_T       = nullptr;
        l.t_W         = nullptr;
        l.t_alphas    = nullptr;
        l.t_biases    = nullptr;
        l.t_mod       = nullptr;
        l.t_add_delta = nullptr;
    }

    const size_t max_tensors = layers.size() * 6 + 4;
    std::map<ggml_backend_buffer_type_t, ggml_context *> ctx_map;
    auto ctx_for_buft = [&](ggml_backend_buffer_type_t buft) -> ggml_context * {
        auto it = ctx_map.find(buft);
        if (it != ctx_map.end()) return it->second;
        ggml_init_params p = {
            /* .mem_size   = */ max_tensors * ggml_tensor_overhead() + 4096,
            /* .mem_buffer = */ nullptr,
            /* .no_alloc   = */ true,
        };
        ggml_context * ctx = ggml_init(p);
        if (!ctx) return nullptr;
        ctx_map[buft] = ctx;
        ctxs.emplace_back(ctx);
        return ctx;
    };

    for (auto & l : layers) {
        ggml_backend_buffer_type_t buft = model.select_buft(l.layer_id);
        ggml_context * ctx = ctx_for_buft(buft);
        if (!ctx) {
            err_out = "Failed to allocate ggml_context for GLP layer";
            return false;
        }
        if (mode == LLAMA_GLP_MODE_ADD) {
            l.t_add_delta = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, 1);
            ggml_format_name(l.t_add_delta, "glp.add.%d", l.layer_id);
        } else {
            l.t_V_T    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, rank, width);
            l.t_W      = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, rank);
            l.t_alphas = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, rank, 1);
            ggml_format_name(l.t_V_T,    "glp.vt.%d", l.layer_id);
            ggml_format_name(l.t_W,      "glp.w.%d",  l.layer_id);
            ggml_format_name(l.t_alphas, "glp.a.%d",  l.layer_id);
            if (!l.biases.empty()) {
                l.t_biases = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, rank, 1);
                ggml_format_name(l.t_biases, "glp.b.%d", l.layer_id);
            }
            if (!l.mod_vec.empty()) {
                l.t_mod = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, 1);
                ggml_format_name(l.t_mod, "glp.mod.%d", l.layer_id);
            }
        }
    }

    if (has_gate && !gate_vec.empty()) {
        ggml_backend_buffer_type_t buft = model.select_buft(gate_layer);
        ggml_context * ctx = ctx_for_buft(buft);
        if (!ctx) {
            err_out = "Failed to allocate ggml_context for GLP gate";
            return false;
        }
        t_gate = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, 1);
        ggml_format_name(t_gate, "glp.gate.%d", gate_layer);
    }

    bufs.reserve(ctx_map.size());
    for (const auto & [buft, ctx] : ctx_map) {
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
        if (!buf) {
            err_out = "Failed to allocate backend buffer for GLP tensors";
            return false;
        }
        ggml_backend_buffer_clear(buf, 0);
        bufs.emplace_back(buf);
    }

    // Populate tensor bytes
    for (auto & l : layers) {
        if (mode == LLAMA_GLP_MODE_ADD) {
            std::vector<float> delta(width, 0.0f);
            for (uint32_t j = 0; j < rank; ++j) {
                const float a = l.alphas[j];
                if (a == 0.0f) continue;
                for (uint32_t c = 0; c < width; ++c) {
                    delta[c] += a * l.dirs[size_t(j) * width + c];
                }
            }
            ggml_backend_tensor_set(l.t_add_delta, delta.data(), 0, delta.size() * sizeof(float));
        } else {
            // t_V_T has shape [rank, width]: element (j, c) at index c * rank + j
            std::vector<float> v_t(size_t(rank) * width, 0.0f);
            for (uint32_t j = 0; j < rank; ++j) {
                for (uint32_t c = 0; c < width; ++c) {
                    v_t[size_t(c) * rank + j] = l.dirs[size_t(j) * width + c];
                }
            }
            ggml_backend_tensor_set(l.t_V_T, v_t.data(), 0, v_t.size() * sizeof(float));
            const auto & w_src = l.probes.empty() ? l.dirs : l.probes;
            ggml_backend_tensor_set(l.t_W, w_src.data(), 0, w_src.size() * sizeof(float));
            ggml_backend_tensor_set(l.t_alphas, l.alphas.data(), 0, l.alphas.size() * sizeof(float));
            if (l.t_biases) {
                ggml_backend_tensor_set(l.t_biases, l.biases.data(), 0, l.biases.size() * sizeof(float));
            }
            if (l.t_mod) {
                ggml_backend_tensor_set(l.t_mod, l.mod_vec.data(), 0, l.mod_vec.size() * sizeof(float));
            }
        }
    }
    if (t_gate) {
        ggml_backend_tensor_set(t_gate, gate_vec.data(), 0, gate_vec.size() * sizeof(float));
    }
    return true;
}

std::shared_ptr<llama_glp_vector> llama_glp_vector::load_file(
        const llama_model & model,
        const std::string & path,
        std::string       & err_out) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        err_out = "Cannot open control vector file: " + path;
        return nullptr;
    }
    const std::streamsize sz = f.tellg();
    if (sz <= 0 || sz > (512LL << 20)) {
        err_out = "Invalid control vector file size: " + path;
        return nullptr;
    }
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    f.seekg(0, std::ios::beg);
    if (!f.read(reinterpret_cast<char *>(buf.data()), sz)) {
        err_out = "Failed to read control vector file: " + path;
        return nullptr;
    }
    return load_bytes(model, buf.data(), buf.size(), err_out);
}

std::shared_ptr<llama_glp_vector> llama_glp_vector::load_bytes(
        const llama_model & model,
        const uint8_t     * data,
        size_t              size,
        std::string       & err_out) {
    GgufMem gf;
    if (!parse_gguf_mem(data, size, gf, err_out)) {
        return nullptr;
    }

    const uint32_t model_n_embd  = static_cast<uint32_t>(model.hparams.n_embd);
    const uint32_t model_n_layer = static_cast<uint32_t>(model.hparams.n_layer());

    bool has_glp_key = false;
    for (const auto & [k, _] : gf.kvs) {
        if (k.size() >= 4 && k.compare(0, 4, "glp.") == 0) {
            has_glp_key = true;
            break;
        }
    }

    auto out = std::make_shared<llama_glp_vector>();
    out->width = model_n_embd;

    // -----------------------------------------------------------------------
    // Legacy llama.cpp additive layout (no glp.* keys)
    // -----------------------------------------------------------------------
    if (!has_glp_key) {
        out->layout = LLAMA_GLP_LAYOUT_ADD_LEGACY;
        out->mode   = LLAMA_GLP_MODE_ADD;
        out->spec_version = 1;
        out->rank   = 1;
        out->alpha_default = 1.0f;

        std::vector<RawTensorEntry> dirs;
        for (const auto & t : gf.tensors) {
            uint32_t lid = 0, did = 0;
            const int rc = parse_indexed_tensor_name(t.name, "direction.", lid, did);
            if (rc == 0) continue;
            if (rc < 0 || did != 0) {
                err_out = "Malformed additive tensor name '" + t.name + "'";
                return nullptr;
            }
            if (t.ggml_type != GGML_TYPE_F32 || t.dims.size() != 1 || t.dims[0] != model_n_embd) {
                err_out = t.name + ": expected 1-D F32 of width " + std::to_string(model_n_embd);
                return nullptr;
            }
            if (lid >= model_n_layer) {
                err_out = t.name + ": layer " + std::to_string(lid) + " >= model n_layer " + std::to_string(model_n_layer);
                return nullptr;
            }
            RawTensorEntry e;
            e.layer  = lid;
            e.dir    = 0;
            e.raw    = t.data;
            e.nbytes = t.nbytes;
            e.vals.resize(model_n_embd);
            std::memcpy(e.vals.data(), t.data, t.nbytes);
            for (float v : e.vals) {
                if (!std::isfinite(v)) {
                    err_out = t.name + ": contains non-finite value";
                    return nullptr;
                }
            }
            dirs.push_back(std::move(e));
        }
        if (dirs.empty()) {
            err_out = "Control vector contains no direction.<N> tensors";
            return nullptr;
        }
        std::sort(dirs.begin(), dirs.end(), [](const RawTensorEntry & a, const RawTensorEntry & b) {
            return a.layer < b.layer;
        });
        Sha256 h_sha;
        for (const auto & e : dirs) {
            h_sha.update(e.raw, e.nbytes);
            llama_glp_layer l;
            l.layer_id = static_cast<int32_t>(e.layer);
            l.dirs     = e.vals;
            l.alphas   = { 1.0f };
            out->layers.push_back(std::move(l));
        }
        out->content_sha256 = h_sha.final_hex();
        out->recompute_runtime_digest();
        if (!out->upload_device_tensors(model, err_out)) return nullptr;
        return out;
    }

    // -----------------------------------------------------------------------
    // GLP v1..v6 layout (fail-closed validation)
    // -----------------------------------------------------------------------
    out->layout = LLAMA_GLP_LAYOUT_GLP;

    // 1. glp.spec_version (default 1, supported 1..6)
    uint32_t spec_ver = 1;
    if (const auto * kv = gf.find("glp.spec_version")) {
        uint64_t v = 0;
        if (!is_unsigned_kv(*kv, v)) {
            err_out = "glp.spec_version must be an unsigned integer";
            return nullptr;
        }
        if (v < 1 || v > 6) {
            err_out = "Unsupported glp.spec_version=" + std::to_string(v) + " (supported: 1..6)";
            return nullptr;
        }
        spec_ver = static_cast<uint32_t>(v);
    }
    out->spec_version = spec_ver;

    // 2. glp.mode (required)
    const auto * mode_kv = gf.find("glp.mode");
    if (!mode_kv || mode_kv->type != GT_STRING) {
        err_out = "Missing or non-string glp.mode";
        return nullptr;
    }
    const std::string mode_s = to_lower(trim(mode_kv->str));
    if (mode_s == "project") {
        out->mode = LLAMA_GLP_MODE_PROJECT;
    } else if (mode_s == "add") {
        out->mode = LLAMA_GLP_MODE_ADD;
    } else {
        err_out = "Unsupported glp.mode='" + mode_kv->str + "' (expected 'project' or 'add')";
        return nullptr;
    }

    // 3. glp.hook_point
    std::string hook_point = "residual_stream_post_layer";
    if (const auto * kv = gf.find("glp.hook_point")) {
        if (kv->type != GT_STRING) {
            err_out = "glp.hook_point must be a string";
            return nullptr;
        }
        hook_point = trim(kv->str);
    }
    const bool is_fold_hook = (hook_point == "hc_fold_pre_engram");
    const bool valid_hook =
            hook_point == "residual_stream_post_layer" ||
            hook_point == "ffn_out_pre_residual" ||
            hook_point == "attn_out_pre_residual" ||
            is_fold_hook;
    if (!valid_hook) {
        err_out = "Unrecognized glp.hook_point='" + hook_point + "'";
        return nullptr;
    }
    if (is_fold_hook && spec_ver < 3) {
        err_out = "glp.hook_point='hc_fold_pre_engram' requires glp.spec_version >= 3";
        return nullptr;
    }
    llama_glp_hook_site hook_site = LLAMA_GLP_SITE_RESIDUAL;
    if (hook_point == "residual_stream_post_layer") {
        hook_site = LLAMA_GLP_SITE_RESIDUAL;
    } else if (hook_point == "attn_out_pre_residual") {
        hook_site = LLAMA_GLP_SITE_ATTN_OUT;
    } else if (hook_point == "ffn_out_pre_residual") {
        hook_site = LLAMA_GLP_SITE_FFN_OUT;
    } else {
        err_out = "Unsupported glp.hook_point='" + hook_point + "' (supported: residual_stream_post_layer, attn_out_pre_residual, ffn_out_pre_residual)";
        return nullptr;
    }
    out->hook_point = hook_point;
    out->hook_site  = hook_site;

    if (const auto * da = gf.find("glp.derived_at")) {
        if (da->type == GT_STRING && !da->str.empty() && trim(da->str) != hook_point) {
            out->warnings.push_back("glp.derived_at='" + da->str + "' differs from glp.hook_point='" + hook_point + "'");
        }
    }

    // 4. glp.rank & glp.orthonormal
    uint32_t rank = 1;
    if (const auto * kv = gf.find("glp.rank")) {
        uint64_t r = 0;
        if (!is_unsigned_kv(*kv, r) || r == 0 || r > 64) {
            err_out = "glp.rank must be an integer in 1..64";
            return nullptr;
        }
        if (r > 1 && spec_ver < 2) {
            err_out = "glp.rank > 1 requires glp.spec_version >= 2";
            return nullptr;
        }
        rank = static_cast<uint32_t>(r);
    }
    out->rank = rank;

    if (const auto * kv = gf.find("glp.orthonormal")) {
        if (kv->type != GT_BOOL) {
            err_out = "glp.orthonormal must be bool";
            return nullptr;
        }
        if (out->mode == LLAMA_GLP_MODE_PROJECT && rank > 1 && !kv->b) {
            err_out = "glp.rank > 1 with glp.mode='project' requires glp.orthonormal=true";
            return nullptr;
        }
    } else if (out->mode == LLAMA_GLP_MODE_PROJECT && rank > 1) {
        err_out = "glp.rank > 1 with glp.mode='project' requires glp.orthonormal=true";
        return nullptr;
    }

    // 5. alpha_default, dir_scales, layer_scales
    float alpha_default = 1.0f;
    if (const auto * kv = gf.find("glp.alpha_default")) {
        double v = 0.0;
        if (!is_numeric_kv(*kv, v) || !std::isfinite(v)) {
            err_out = "glp.alpha_default must be a finite number";
            return nullptr;
        }
        alpha_default = static_cast<float>(v);
    }
    out->alpha_default = alpha_default;

    std::vector<float> dir_scales(rank, 1.0f);
    if (const auto * kv = gf.find("glp.dir_scales")) {
        if (spec_ver < 2) {
            err_out = "glp.dir_scales requires glp.spec_version >= 2";
            return nullptr;
        }
        if (kv->type != GT_STRING) {
            err_out = "glp.dir_scales must be a comma-separated string";
            return nullptr;
        }
        std::vector<float> parsed;
        std::stringstream ss(kv->str);
        std::string tok;
        while (std::getline(ss, tok, ',')) {
            double v = 0.0;
            if (!parse_strict_double(tok, v)) {
                err_out = "glp.dir_scales: invalid float '" + tok + "'";
                return nullptr;
            }
            parsed.push_back(static_cast<float>(v));
        }
        if (parsed.size() != rank) {
            err_out = "glp.dir_scales length (" + std::to_string(parsed.size()) + ") != glp.rank (" + std::to_string(rank) + ")";
            return nullptr;
        }
        dir_scales = std::move(parsed);
    }

    std::map<uint32_t, double> layer_scales;
    if (const auto * kv = gf.find("glp.layer_scales")) {
        if (spec_ver < 2) {
            err_out = "glp.layer_scales requires glp.spec_version >= 2";
            return nullptr;
        }
        if (kv->type != GT_STRING) {
            err_out = "glp.layer_scales must be a string";
            return nullptr;
        }
        if (!parse_layer_float_map(kv->str, "glp.layer_scales", layer_scales, err_out)) return nullptr;
    }

    // 6. v4 clamp, clamp_tau, layer_taus, stream_convention, orientation_margin, layer_biases
    if (const auto * kv = gf.find("glp.clamp")) {
        if (spec_ver < 4) { err_out = "glp.clamp requires glp.spec_version >= 4"; return nullptr; }
        if (out->mode != LLAMA_GLP_MODE_PROJECT) { err_out = "glp.clamp requires glp.mode='project'"; return nullptr; }
        if (kv->type != GT_STRING) { err_out = "glp.clamp must be a string"; return nullptr; }
        const std::string cs = to_lower(trim(kv->str));
        if (cs == "none") out->clamp = LLAMA_GLP_CLAMP_NONE;
        else if (cs == "relu") out->clamp = LLAMA_GLP_CLAMP_RELU;
        else { err_out = "Unsupported glp.clamp='" + kv->str + "'"; return nullptr; }
    }

    if (const auto * kv = gf.find("glp.clamp_tau")) {
        if (spec_ver < 4) { err_out = "glp.clamp_tau requires glp.spec_version >= 4"; return nullptr; }
        if (out->mode != LLAMA_GLP_MODE_PROJECT) { err_out = "glp.clamp_tau requires glp.mode='project'"; return nullptr; }
        double v = 0.0;
        if (!is_numeric_kv(*kv, v) || !std::isfinite(v) || v < 0.0) {
            err_out = "glp.clamp_tau must be finite and >= 0.0";
            return nullptr;
        }
        out->clamp_tau = static_cast<float>(v);
    }

    std::map<uint32_t, double> layer_taus;
    if (const auto * kv = gf.find("glp.layer_taus")) {
        if (spec_ver < 4) { err_out = "glp.layer_taus requires glp.spec_version >= 4"; return nullptr; }
        if (out->mode != LLAMA_GLP_MODE_PROJECT) { err_out = "glp.layer_taus requires glp.mode='project'"; return nullptr; }
        if (kv->type != GT_STRING) { err_out = "glp.layer_taus must be a string"; return nullptr; }
        if (!parse_layer_float_map(kv->str, "glp.layer_taus", layer_taus, err_out)) return nullptr;
        for (const auto & [lid, tv] : layer_taus) {
            if (tv < 0.0) { err_out = "glp.layer_taus[" + std::to_string(lid) + "] must be >= 0.0"; return nullptr; }
        }
    }

    if (const auto * kv = gf.find("glp.stream_convention")) {
        if (spec_ver < 4) { err_out = "glp.stream_convention requires glp.spec_version >= 4"; return nullptr; }
        if (kv->type != GT_STRING) { err_out = "glp.stream_convention must be a string"; return nullptr; }
        const std::string sc = to_lower(trim(kv->str));
        if (sc == "single") out->stream_convention = LLAMA_GLP_STREAM_SINGLE;
        else if (sc == "mean") out->stream_convention = LLAMA_GLP_STREAM_MEAN;
        else if (sc == "per_stream") out->stream_convention = LLAMA_GLP_STREAM_PER_STREAM;
        else if (sc == "concat") out->stream_convention = LLAMA_GLP_STREAM_CONCAT;
        else { err_out = "Unsupported glp.stream_convention='" + kv->str + "'"; return nullptr; }
    }

    std::vector<IndexedFloat> orientation_entries;
    if (const auto * kv = gf.find("glp.orientation_margin")) {
        if (spec_ver < 4) { err_out = "glp.orientation_margin requires glp.spec_version >= 4"; return nullptr; }
        if (kv->type != GT_STRING) { err_out = "glp.orientation_margin must be a string"; return nullptr; }
        if (!parse_indexed_float_map(kv->str, rank, "glp.orientation_margin", true, orientation_entries, err_out)) return nullptr;
    } else if (out->clamp == LLAMA_GLP_CLAMP_RELU) {
        out->warnings.push_back("glp.clamp='relu' without glp.orientation_margin attestation");
    }

    std::vector<IndexedFloat> bias_entries;
    if (const auto * kv = gf.find("glp.layer_biases")) {
        if (spec_ver < 4) { err_out = "glp.layer_biases requires glp.spec_version >= 4"; return nullptr; }
        if (out->mode != LLAMA_GLP_MODE_PROJECT) { err_out = "glp.layer_biases requires glp.mode='project'"; return nullptr; }
        if (kv->type != GT_STRING) { err_out = "glp.layer_biases must be a string"; return nullptr; }
        if (!parse_indexed_float_map(kv->str, rank, "glp.layer_biases", false, bias_entries, err_out)) return nullptr;
    }

    // 7. v5 preserve_norm & apply_scope (GLP-0005; native glp.* keys only)
    out->preserve_norm = false;
    if (const auto * kv = gf.find("glp.preserve_norm")) {
        if (spec_ver < 5) { err_out = "glp.preserve_norm requires glp.spec_version >= 5"; return nullptr; }
        if (kv->type != GT_BOOL) { err_out = "glp.preserve_norm must be strict GGUF bool"; return nullptr; }
        out->preserve_norm = kv->b;
    }
    if (out->preserve_norm && out->mode != LLAMA_GLP_MODE_PROJECT) {
        err_out = "glp.preserve_norm=true requires glp.mode='project'";
        return nullptr;
    }

    out->apply_scope = LLAMA_GLP_SCOPE_ALL;
    if (const auto * kv = gf.find("glp.apply_scope")) {
        if (spec_ver < 5) { err_out = "glp.apply_scope requires glp.spec_version >= 5"; return nullptr; }
        if (kv->type != GT_STRING) { err_out = "glp.apply_scope must be a string"; return nullptr; }
        const std::string s = to_lower(trim(kv->str));
        if (s == "all") out->apply_scope = LLAMA_GLP_SCOPE_ALL;
        else if (s == "decode_only") out->apply_scope = LLAMA_GLP_SCOPE_DECODE_ONLY;
        else { err_out = "Unsupported glp.apply_scope='" + kv->str + "' (expected 'all' or 'decode_only')"; return nullptr; }
    }

    // 8. v6 response_knee, layer_knees, gate_*, mod_*
    float response_knee = 0.0f;
    if (const auto * kv = gf.find("glp.response_knee")) {
        if (spec_ver < 6) { err_out = "glp.response_knee requires glp.spec_version >= 6"; return nullptr; }
        if (out->mode != LLAMA_GLP_MODE_PROJECT) { err_out = "glp.response_knee requires glp.mode='project'"; return nullptr; }
        double v = 0.0;
        if (!is_numeric_kv(*kv, v) || !std::isfinite(v) || v < 0.0) {
            err_out = "glp.response_knee must be finite and >= 0.0";
            return nullptr;
        }
        if (v > 0.0 && out->clamp != LLAMA_GLP_CLAMP_RELU) {
            err_out = "glp.response_knee > 0 requires glp.clamp='relu'";
            return nullptr;
        }
        response_knee = static_cast<float>(v);
    }

    std::map<uint32_t, double> layer_knees;
    if (const auto * kv = gf.find("glp.layer_knees")) {
        if (spec_ver < 6) { err_out = "glp.layer_knees requires glp.spec_version >= 6"; return nullptr; }
        if (out->mode != LLAMA_GLP_MODE_PROJECT) { err_out = "glp.layer_knees requires glp.mode='project'"; return nullptr; }
        if (kv->type != GT_STRING) { err_out = "glp.layer_knees must be a string"; return nullptr; }
        if (!parse_layer_float_map(kv->str, "glp.layer_knees", layer_knees, err_out)) return nullptr;
        for (const auto & [lid, kv_val] : layer_knees) {
            if (kv_val < 0.0) { err_out = "glp.layer_knees[" + std::to_string(lid) + "] must be >= 0.0"; return nullptr; }
            if (kv_val > 0.0 && out->clamp != LLAMA_GLP_CLAMP_RELU) {
                err_out = "glp.layer_knees > 0 requires glp.clamp='relu'";
                return nullptr;
            }
        }
    }

    bool has_gate_key = false;
    bool has_any_gate_meta = false;
    uint32_t gate_layer_decl = 0;
    if (const auto * kv = gf.find("glp.gate_layer")) {
        if (spec_ver < 6) { err_out = "glp.gate_layer requires glp.spec_version >= 6"; return nullptr; }
        uint64_t gl = 0;
        if (!is_unsigned_kv(*kv, gl)) { err_out = "glp.gate_layer must be an unsigned integer"; return nullptr; }
        if (gl >= model_n_layer) {
            err_out = "glp.gate_layer=" + std::to_string(gl) + " >= model n_layer " + std::to_string(model_n_layer);
            return nullptr;
        }
        gate_layer_decl = static_cast<uint32_t>(gl);
        has_gate_key = true;
        has_any_gate_meta = true;
    }

    auto read_v6_float = [&](const char * kname, float & dst, bool unit_range, bool non_negative) -> bool {
        if (const auto * kv = gf.find(kname)) {
            if (spec_ver < 6) { err_out = std::string(kname) + " requires glp.spec_version >= 6"; return false; }
            has_any_gate_meta = true;
            double v = 0.0;
            if (!is_numeric_kv(*kv, v) || !std::isfinite(v)) {
                err_out = std::string(kname) + " must be a finite number";
                return false;
            }
            if (non_negative && v < 0.0) {
                err_out = std::string(kname) + " must be >= 0.0";
                return false;
            }
            if (unit_range && (v < 0.0 || v > 1.0)) {
                err_out = std::string(kname) + " must be in [0, 1]";
                return false;
            }
            dst = static_cast<float>(v);
        }
        return true;
    };
    if (!read_v6_float("glp.gate_bias",  out->gate_bias,  false, false)) return nullptr;
    if (!read_v6_float("glp.gate_beta",  out->gate_beta,  false, true))  return nullptr;
    if (!read_v6_float("glp.gate_floor", out->gate_floor, true,  false)) return nullptr;
    if (!read_v6_float("glp.gate_ceil",  out->gate_ceil,  true,  false)) return nullptr;
    if (out->gate_ceil < out->gate_floor) {
        err_out = "glp.gate_ceil < glp.gate_floor";
        return nullptr;
    }

    bool has_any_mod_meta = false;
    if (const auto * kv = gf.find("glp.mod_beta")) {
        if (spec_ver < 6) { err_out = "glp.mod_beta requires glp.spec_version >= 6"; return nullptr; }
        if (out->mode != LLAMA_GLP_MODE_PROJECT) { err_out = "glp.mod_beta requires glp.mode='project'"; return nullptr; }
        double v = 0.0;
        if (!is_numeric_kv(*kv, v) || !std::isfinite(v) || v < 0.0) { err_out = "glp.mod_beta must be finite and >= 0.0"; return nullptr; }
        out->mod_beta = static_cast<float>(v);
        has_any_mod_meta = true;
    }

    std::map<uint32_t, double> mod_biases;
    if (const auto * kv = gf.find("glp.mod_biases")) {
        if (spec_ver < 6) { err_out = "glp.mod_biases requires glp.spec_version >= 6"; return nullptr; }
        if (out->mode != LLAMA_GLP_MODE_PROJECT) { err_out = "glp.mod_biases requires glp.mode='project'"; return nullptr; }
        if (kv->type != GT_STRING) { err_out = "glp.mod_biases must be a string"; return nullptr; }
        if (!parse_layer_float_map(kv->str, "glp.mod_biases", mod_biases, err_out)) return nullptr;
        if (!mod_biases.empty()) has_any_mod_meta = true;
    }

    // 9. Scan direction.*, probe.*, gate.*, mod.* tensors
    std::vector<RawTensorEntry> dir_entries, probe_entries, gate_entries, mod_entries;
    for (const auto & t : gf.tensors) {
        uint32_t lid = 0, did = 0;
        int kind = 0; // 1=dir, 2=probe, 3=gate, 4=mod
        int rc = parse_indexed_tensor_name(t.name, "direction.", lid, did);
        if (rc < 0) { err_out = "Malformed direction tensor name '" + t.name + "'"; return nullptr; }
        if (rc == 1) kind = 1;
        if (kind == 0) {
            rc = parse_indexed_tensor_name(t.name, "probe.", lid, did);
            if (rc < 0) { err_out = "Malformed probe tensor name '" + t.name + "'"; return nullptr; }
            if (rc == 1) kind = 2;
        }
        if (kind == 0) {
            rc = parse_indexed_tensor_name(t.name, "gate.", lid, did);
            if (rc < 0) { err_out = "Malformed gate tensor name '" + t.name + "'"; return nullptr; }
            if (rc == 1) kind = 3;
        }
        if (kind == 0) {
            rc = parse_indexed_tensor_name(t.name, "mod.", lid, did);
            if (rc < 0) { err_out = "Malformed mod tensor name '" + t.name + "'"; return nullptr; }
            if (rc == 1) kind = 4;
        }
        if (kind == 0) continue;

        if (kind == 2) {
            if (spec_ver < 4) { err_out = t.name + ": probe.* requires glp.spec_version >= 4"; return nullptr; }
            if (out->mode != LLAMA_GLP_MODE_PROJECT) { err_out = t.name + ": probe.* requires glp.mode='project'"; return nullptr; }
        } else if (kind == 3) {
            if (spec_ver < 6) { err_out = t.name + ": gate.* requires glp.spec_version >= 6"; return nullptr; }
            if (did != 0) { err_out = t.name + ": gate tensor must be single-vector gate.<L>"; return nullptr; }
        } else if (kind == 4) {
            if (spec_ver < 6) { err_out = t.name + ": mod.* requires glp.spec_version >= 6"; return nullptr; }
            if (out->mode != LLAMA_GLP_MODE_PROJECT) { err_out = t.name + ": mod.* requires glp.mode='project'"; return nullptr; }
            if (did != 0) { err_out = t.name + ": mod tensor must be single-vector mod.<L>"; return nullptr; }
        }

        if (t.ggml_type != GGML_TYPE_F32) {
            err_out = t.name + ": expected F32 dtype";
            return nullptr;
        }
        if (t.dims.size() != 1 || t.dims[0] != model_n_embd) {
            err_out = t.name + ": expected 1-D width " + std::to_string(model_n_embd) + " (got " +
                      (t.dims.empty() ? "0" : std::to_string(t.dims[0])) + ")";
            return nullptr;
        }
        if (lid >= model_n_layer) {
            err_out = t.name + ": layer " + std::to_string(lid) + " >= model n_layer " + std::to_string(model_n_layer);
            return nullptr;
        }

        RawTensorEntry e;
        e.layer  = lid;
        e.dir    = did;
        e.raw    = t.data;
        e.nbytes = t.nbytes;
        e.vals.resize(model_n_embd);
        std::memcpy(e.vals.data(), t.data, t.nbytes);
        bool any_nz = false;
        for (float v : e.vals) {
            if (!std::isfinite(v)) { err_out = t.name + ": contains non-finite value"; return nullptr; }
            if (v != 0.0f) any_nz = true;
        }
        if (!any_nz) { err_out = t.name + ": all-zero tensor is forbidden"; return nullptr; }

        if (kind == 1) dir_entries.push_back(std::move(e));
        else if (kind == 2) probe_entries.push_back(std::move(e));
        else if (kind == 3) gate_entries.push_back(std::move(e));
        else mod_entries.push_back(std::move(e));
    }

    if (dir_entries.empty()) {
        err_out = "GLP file contains no direction.<N> tensors";
        return nullptr;
    }
    auto entry_lt = [](const RawTensorEntry & a, const RawTensorEntry & b) {
        return a.layer != b.layer ? (a.layer < b.layer) : (a.dir < b.dir);
    };
    std::sort(dir_entries.begin(), dir_entries.end(), entry_lt);
    for (size_t i = 1; i < dir_entries.size(); ++i) {
        if (dir_entries[i].layer == dir_entries[i - 1].layer && dir_entries[i].dir == dir_entries[i - 1].dir) {
            err_out = "Duplicate direction tensor for layer " + std::to_string(dir_entries[i].layer);
            return nullptr;
        }
    }
    if (dir_entries.size() % rank != 0) {
        err_out = "Direction tensor count is not a multiple of glp.rank";
        return nullptr;
    }

    const size_t n_steered = dir_entries.size() / rank;
    std::set<uint32_t> steered_layers;
    for (size_t li = 0; li < n_steered; ++li) {
        const uint32_t base_l = dir_entries[li * rank].layer;
        steered_layers.insert(base_l);
        for (uint32_t j = 0; j < rank; ++j) {
            if (dir_entries[li * rank + j].layer != base_l || dir_entries[li * rank + j].dir != j) {
                err_out = "Layer " + std::to_string(base_l) + ": direction indices not contiguous 0.." + std::to_string(rank - 1);
                return nullptr;
            }
        }
    }

    // Cross-check glp.layer_ids_zero_based if present
    if (const auto * kv = gf.find("glp.layer_ids_zero_based")) {
        if (kv->type != GT_STRING) { err_out = "glp.layer_ids_zero_based must be a string"; return nullptr; }
        std::vector<uint32_t> listed;
        std::stringstream ss(kv->str);
        std::string tok;
        while (std::getline(ss, tok, ',')) {
            tok = trim(tok);
            if (tok.empty()) continue;
            uint32_t lid = 0;
            if (!parse_strict_uint(tok, lid)) { err_out = "Invalid glp.layer_ids_zero_based entry"; return nullptr; }
            listed.push_back(lid);
        }
        std::sort(listed.begin(), listed.end());
        std::vector<uint32_t> actual(steered_layers.begin(), steered_layers.end());
        if (listed != actual) {
            err_out = "glp.layer_ids_zero_based does not match direction.* layers";
            return nullptr;
        }
    }

    // 10. Validate probe.* parity & orphan probe_sha256
    const bool has_probes = !probe_entries.empty();
    std::string declared_probe_sha;
    bool has_declared_probe_sha = false;
    if (const auto * kv = gf.find("glp.probe_sha256")) {
        if (spec_ver < 4) { err_out = "glp.probe_sha256 requires glp.spec_version >= 4"; return nullptr; }
        if (kv->type != GT_STRING) { err_out = "glp.probe_sha256 must be a string"; return nullptr; }
        declared_probe_sha = to_lower(trim(kv->str));
        has_declared_probe_sha = true;
    }
    if (has_declared_probe_sha && !has_probes) {
        err_out = "Orphan glp.probe_sha256 without any probe.* tensors";
        return nullptr;
    }
    if (has_probes) {
        std::sort(probe_entries.begin(), probe_entries.end(), entry_lt);
        if (probe_entries.size() != dir_entries.size()) {
            err_out = "probe.* tensor count does not match direction.* tensor count";
            return nullptr;
        }
        for (size_t i = 0; i < dir_entries.size(); ++i) {
            if (probe_entries[i].layer != dir_entries[i].layer || probe_entries[i].dir != dir_entries[i].dir) {
                err_out = "probe.* layer/dir set does not match direction.*";
                return nullptr;
            }
        }
    }

    // 11. Sort v6 gate/mod and verify canonical grouped glp.content_sha256 = sha256(dirs || probes || gate || mod)
    std::sort(gate_entries.begin(), gate_entries.end(), entry_lt);
    std::sort(mod_entries.begin(), mod_entries.end(), entry_lt);

    Sha256 h_unified;
    for (const auto & e : dir_entries) h_unified.update(e.raw, e.nbytes);

    if (has_probes) {
        Sha256 h_probes;
        for (const auto & e : probe_entries) {
            h_probes.update(e.raw, e.nbytes);
            h_unified.update(e.raw, e.nbytes);
        }
        const std::string sha_probes_hex = h_probes.final_hex();
        if (has_declared_probe_sha && declared_probe_sha != sha_probes_hex) {
            err_out = "glp.probe_sha256 mismatch";
            return nullptr;
        }
    }
    for (const auto & e : gate_entries) h_unified.update(e.raw, e.nbytes);
    for (const auto & e : mod_entries)  h_unified.update(e.raw, e.nbytes);

    const std::string sha_unified_hex = h_unified.final_hex();
    if (const auto * kv = gf.find("glp.content_sha256")) {
        if (kv->type != GT_STRING) { err_out = "glp.content_sha256 must be a string"; return nullptr; }
        const std::string decl_c = to_lower(trim(kv->str));
        if (decl_c != sha_unified_hex) {
            err_out = "glp.content_sha256 mismatch";
            return nullptr;
        }
    }
    out->content_sha256 = sha_unified_hex;

    // 12. Check referenced layers across all maps & v6 gate/mod tensors
    for (const auto & [lid, _] : layer_scales) {
        if (!steered_layers.count(lid)) { err_out = "glp.layer_scales references missing layer " + std::to_string(lid); return nullptr; }
    }
    for (const auto & [lid, _] : layer_taus) {
        if (!steered_layers.count(lid)) { err_out = "glp.layer_taus references missing layer " + std::to_string(lid); return nullptr; }
    }
    for (const auto & [lid, _] : layer_knees) {
        if (!steered_layers.count(lid)) { err_out = "glp.layer_knees references missing layer " + std::to_string(lid); return nullptr; }
    }
    for (const auto & e : orientation_entries) {
        if (!steered_layers.count(e.layer)) { err_out = "glp.orientation_margin references missing layer " + std::to_string(e.layer); return nullptr; }
    }
    for (const auto & e : bias_entries) {
        if (!steered_layers.count(e.layer)) { err_out = "glp.layer_biases references missing layer " + std::to_string(e.layer); return nullptr; }
    }
    if (!verify_full_rank_coverage(bias_entries, rank, "glp.layer_biases", err_out)) return nullptr;
    if (!verify_full_rank_coverage(orientation_entries, rank, "glp.orientation_margin", err_out)) return nullptr;

    if (gate_entries.size() > 1) {
        err_out = "At most one gate.<L> tensor is supported";
        return nullptr;
    }
    if (gate_entries.empty() && has_any_gate_meta) {
        err_out = "Orphan glp.gate_* metadata declared without matching gate.<L> tensor";
        return nullptr;
    }
    if (gate_entries.size() == 1) {
        if (out->apply_scope != LLAMA_GLP_SCOPE_DECODE_ONLY) {
            err_out = "gate.<L> requires glp.apply_scope='decode_only'";
            return nullptr;
        }
        if (has_gate_key && gate_entries[0].layer != gate_layer_decl) {
            err_out = "gate.<L> tensor layer does not match glp.gate_layer";
            return nullptr;
        }
        if (gate_entries[0].layer > *steered_layers.begin()) {
            err_out = "gate.<L> layer must be <= min(direction.* layers)";
            return nullptr;
        }
        out->has_gate   = true;
        out->gate_layer = static_cast<int32_t>(gate_entries[0].layer);
        out->gate_vec   = gate_entries[0].vals;
    }

    if (mod_entries.empty() && has_any_mod_meta) {
        err_out = "Orphan glp.mod_* metadata declared without mod.<L> tensors";
        return nullptr;
    }
    std::unordered_map<uint32_t, std::vector<float>> mod_by_layer;
    for (const auto & me : mod_entries) {
        if (!steered_layers.count(me.layer)) {
            err_out = "mod." + std::to_string(me.layer) + " references missing steered layer";
            return nullptr;
        }
        if (mod_by_layer.count(me.layer)) {
            err_out = "Duplicate mod." + std::to_string(me.layer) + " tensor";
            return nullptr;
        }
        mod_by_layer[me.layer] = me.vals;
    }
    for (const auto & [lid, _] : mod_biases) {
        if (!mod_by_layer.count(lid)) {
            err_out = "glp.mod_biases references layer " + std::to_string(lid) + " without matching mod.<L> tensor";
            return nullptr;
        }
    }

    // 13. Build per-layer operators, verify orthonormality (rank > 1) & biorthogonality (oblique)
    double max_probe_norm = 0.0;
    bool all_zero_alpha = true;
    out->layers.reserve(n_steered);

    for (size_t li = 0; li < n_steered; ++li) {
        const uint32_t lid = dir_entries[li * rank].layer;
        llama_glp_layer layer;
        layer.layer_id = static_cast<int32_t>(lid);
        layer.dirs.resize(size_t(rank) * model_n_embd);

        // Normalize write directions in project mode
        for (uint32_t j = 0; j < rank; ++j) {
            const auto & src = dir_entries[li * rank + j].vals;
            double sq = 0.0;
            for (float v : src) sq += double(v) * double(v);
            const double norm = std::sqrt(sq);
            if (!(norm > 1e-12)) {
                err_out = "Zero-norm direction tensor at layer " + std::to_string(lid);
                return nullptr;
            }
            const double inv = (out->mode == LLAMA_GLP_MODE_PROJECT) ? (1.0 / norm) : 1.0;
            for (uint32_t c = 0; c < model_n_embd; ++c) {
                layer.dirs[size_t(j) * model_n_embd + c] = static_cast<float>(double(src[c]) * inv);
            }
        }

        // Orthonormality check for rank > 1 project mode
        if (out->mode == LLAMA_GLP_MODE_PROJECT && rank > 1) {
            for (uint32_t i = 0; i < rank; ++i) {
                for (uint32_t j = i + 1; j < rank; ++j) {
                    double dot = 0.0;
                    for (uint32_t c = 0; c < model_n_embd; ++c) {
                        dot += double(layer.dirs[size_t(i) * model_n_embd + c]) *
                               double(layer.dirs[size_t(j) * model_n_embd + c]);
                    }
                    if (std::abs(dot) > 1e-3) {
                        err_out = "Non-orthogonal rank-k directions at layer " + std::to_string(lid) +
                                  " (|cos|=" + std::to_string(std::abs(dot)) + " > 1e-3)";
                        return nullptr;
                    }
                }
            }
        }

        // Oblique probes + biorthogonality check |W V^T - I_k| <= 1e-3
        if (has_probes) {
            layer.probes.resize(size_t(rank) * model_n_embd);
            for (uint32_t j = 0; j < rank; ++j) {
                const auto & psrc = probe_entries[li * rank + j].vals;
                double psq = 0.0;
                for (uint32_t c = 0; c < model_n_embd; ++c) {
                    layer.probes[size_t(j) * model_n_embd + c] = psrc[c];
                    psq += double(psrc[c]) * double(psrc[c]);
                }
                max_probe_norm = std::max(max_probe_norm, std::sqrt(psq));
            }
            for (uint32_t i = 0; i < rank; ++i) {
                for (uint32_t j = 0; j < rank; ++j) {
                    double dot = 0.0;
                    for (uint32_t c = 0; c < model_n_embd; ++c) {
                        dot += double(layer.probes[size_t(i) * model_n_embd + c]) *
                               double(layer.dirs[size_t(j) * model_n_embd + c]);
                    }
                    const double target = (i == j) ? 1.0 : 0.0;
                    if (std::abs(dot - target) > 1e-3) {
                        err_out = "Oblique biorthogonality failed at layer " + std::to_string(lid) +
                                  " (|W V^T - I|=" + std::to_string(std::abs(dot - target)) + " > 1e-3)";
                        return nullptr;
                    }
                }
            }
        }

        // Effective alphas
        const double ls = layer_scales.count(lid) ? layer_scales[lid] : 1.0;
        layer.alphas.resize(rank);
        for (uint32_t j = 0; j < rank; ++j) {
            const float eff = static_cast<float>(double(alpha_default) * double(dir_scales[j]) * ls);
            layer.alphas[j] = eff;
            if (eff != 0.0f) all_zero_alpha = false;
        }

        // Biases
        bool has_lb = false;
        for (const auto & be : bias_entries) {
            if (be.layer == lid) { has_lb = true; break; }
        }
        if (has_lb) {
            layer.biases.assign(rank, 0.0f);
            for (const auto & be : bias_entries) {
                if (be.layer == lid) layer.biases[be.dir] = static_cast<float>(be.val);
            }
        }

        layer.tau  = layer_taus.count(lid)  ? static_cast<float>(layer_taus[lid])  : out->clamp_tau;
        layer.knee = layer_knees.count(lid) ? static_cast<float>(layer_knees[lid]) : response_knee;
        if (mod_by_layer.count(lid)) {
            layer.mod_vec = mod_by_layer[lid];
        }
        layer.mod_bias = mod_biases.count(lid) ? static_cast<float>(mod_biases[lid]) : 0.0f;

        out->layers.push_back(std::move(layer));
    }

    if (has_probes && max_probe_norm > 4.0) {
        out->warnings.push_back("Large oblique probe gain (max ||w||=" + std::to_string(max_probe_norm) + " > 4.0)");
    }

    // Provenance metadata (non-fatal)
    if (const auto * kv = gf.find("controlvector.env.quant_sha256")) {
        if (kv->type == GT_STRING) out->env_quant_sha256 = kv->str;
    }
    if (const auto * kv = gf.find("controlvector.env.kv_cache_quant")) {
        if (kv->type == GT_STRING) out->env_kv_cache_quant = kv->str;
    }

    out->oblique = has_probes || !bias_entries.empty();
    out->is_noop = all_zero_alpha;
    out->recompute_runtime_digest();

    if (!out->upload_device_tensors(model, err_out)) {
        return nullptr;
    }
    return out;
}

std::shared_ptr<llama_glp_vector> llama_glp_vector::clone_with_alpha(
        const llama_model & model,
        float               alpha_override,
        std::string       & err_out) const {
    if (!std::isfinite(alpha_override)) {
        err_out = "alpha_override must be finite";
        return nullptr;
    }
    auto out = std::make_shared<llama_glp_vector>();
    out->layout            = layout;
    out->mode              = mode;
    out->spec_version      = spec_version;
    out->rank              = rank;
    out->width             = width;
    out->hook_point        = hook_point;
    out->hook_site         = hook_site;
    out->alpha_default     = alpha_override;
    out->clamp             = clamp;
    out->clamp_tau         = clamp_tau;
    out->stream_convention = stream_convention;
    out->apply_scope       = apply_scope;
    out->preserve_norm     = preserve_norm;
    out->oblique           = oblique;
    out->has_gate          = has_gate;
    out->gate_layer        = gate_layer;
    out->gate_vec          = gate_vec;
    out->gate_bias         = gate_bias;
    out->gate_beta         = gate_beta;
    out->gate_floor        = gate_floor;
    out->gate_ceil         = gate_ceil;
    out->mod_beta          = mod_beta;
    out->content_sha256    = content_sha256;
    out->warnings          = warnings;
    out->env_quant_sha256  = env_quant_sha256;
    out->env_kv_cache_quant = env_kv_cache_quant;

    const double ratio = (alpha_default != 0.0f) ? (double(alpha_override) / double(alpha_default)) : 0.0;
    bool all_zero = true;
    out->layers.reserve(layers.size());
    for (const auto & src : layers) {
        llama_glp_layer dst;
        dst.layer_id = src.layer_id;
        dst.dirs     = src.dirs;
        dst.probes   = src.probes;
        dst.biases   = src.biases;
        dst.tau      = src.tau;
        dst.knee     = src.knee;
        dst.mod_vec  = src.mod_vec;
        dst.mod_bias = src.mod_bias;
        dst.alphas.resize(src.alphas.size());
        for (size_t j = 0; j < src.alphas.size(); ++j) {
            const float a = (alpha_default != 0.0f)
                ? static_cast<float>(double(src.alphas[j]) * ratio)
                : alpha_override;
            dst.alphas[j] = a;
            if (a != 0.0f) all_zero = false;
        }
        out->layers.push_back(std::move(dst));
    }
    out->is_noop = all_zero;
    out->recompute_runtime_digest();
    if (!out->upload_device_tensors(model, err_out)) {
        return nullptr;
    }
    return out;
}

// ---------------------------------------------------------------------------
// Exact FP32 CPU reference helpers
// ---------------------------------------------------------------------------

float llama_glp_vector::eval_gate_cpu(const float * h_row) const {
    if (!has_gate || gate_vec.empty()) return 1.0f;
    float dot = 0.0f;
    for (uint32_t c = 0; c < width; ++c) dot += h_row[c] * gate_vec[c];
    const float diff = dot - gate_bias;
    float g = 0.0f;
    if (gate_beta == 0.0f) {
        g = (diff > 0.0f) ? 1.0f : 0.0f;
    } else {
        const float z = std::max(-60.0f, std::min(60.0f, gate_beta * diff));
        g = 1.0f / (1.0f + std::exp(-z));
    }
    if (!std::isfinite(g) || g < gate_floor) return 0.0f;
    if (g > gate_ceil) return 1.0f;
    return g;
}

void llama_glp_vector::apply_cpu(float * h, size_t n_tokens, int32_t layer_id, float gate_scale) const {
    if (is_noop || gate_scale == 0.0f) return;
    const auto * op = find_layer(layer_id);
    if (!op) return;

    if (mode == LLAMA_GLP_MODE_ADD) {
        for (size_t t = 0; t < n_tokens; ++t) {
            float * row = h + t * width;
            for (uint32_t j = 0; j < rank; ++j) {
                const float a = op->alphas[j] * gate_scale;
                if (a == 0.0f) continue;
                const float * d = op->dirs.data() + size_t(j) * width;
                for (uint32_t c = 0; c < width; ++c) row[c] += a * d[c];
            }
        }
        return;
    }

    const float * read_dirs = op->probes.empty() ? op->dirs.data() : op->probes.data();
    std::vector<float> coeffs(rank);
    for (size_t t = 0; t < n_tokens; ++t) {
        float * row = h + t * width;
        float row_scale = gate_scale;
        if (!op->mod_vec.empty()) {
            float mp = 0.0f;
            for (uint32_t c = 0; c < width; ++c) mp += row[c] * op->mod_vec[c];
            const float mdot = mp - op->mod_bias;
            float mg = 0.0f;
            if (mod_beta == 0.0f) {
                mg = (mdot > 0.0f) ? 1.0f : 0.0f;
            } else {
                const float z = std::max(-60.0f, std::min(60.0f, mod_beta * mdot));
                mg = 1.0f / (1.0f + std::exp(-z));
            }
            row_scale *= mg;
            if (row_scale == 0.0f) continue;
        }
        bool any_active = false;
        for (uint32_t j = 0; j < rank; ++j) {
            const float * rd = read_dirs + size_t(j) * width;
            float dot = 0.0f;
            for (uint32_t c = 0; c < width; ++c) dot += row[c] * rd[c];
            if (!op->biases.empty()) dot -= op->biases[j];
            if (clamp == LLAMA_GLP_CLAMP_RELU) {
                dot = std::max(dot - op->tau, 0.0f);
                if (op->knee > 0.0f && dot > 0.0f) {
                    dot = dot * (dot / (dot + op->knee));
                }
            }
            const float eff = dot * op->alphas[j] * row_scale;
            coeffs[j] = eff;
            if (eff != 0.0f) any_active = true;
        }
        if (!any_active) continue;

        double old_sq = 0.0, new_sq = 0.0;
        for (uint32_t c = 0; c < width; ++c) {
            const float orig = row[c];
            float delta = 0.0f;
            for (uint32_t j = 0; j < rank; ++j) delta += coeffs[j] * op->dirs[size_t(j) * width + c];
            const float upd = orig - delta;
            row[c] = upd;
            if (preserve_norm) {
                old_sq += double(orig) * double(orig);
                new_sq += double(upd) * double(upd);
            }
        }
        if (preserve_norm) {
            const double on = std::sqrt(old_sq);
            const double nn = std::sqrt(new_sq);
            if (on > 1e-6 && nn > 1e-6) {
                const float s = static_cast<float>(on / nn);
                if (std::isfinite(s)) {
                    for (uint32_t c = 0; c < width; ++c) row[c] *= s;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Backend-agnostic GGML graph ops (CUDA, Metal, Vulkan, ROCm, CPU)
// ---------------------------------------------------------------------------

ggml_tensor * llama_glp_build_layer(
        ggml_context                  * ctx0,
        llm_graph_result              * res,
        const llama_ubatch            & ubatch,
        ggml_tensor                   * cur,
        int32_t                         il,
        const llama_glp_runtime_state & rt,
        ggml_tensor                  *& t_gate_io,
        ggml_tensor                  *& t_pos_mask_io,
        llama_glp_hook_site             site) {
    if (!rt.active() || !cur) {
        return cur;
    }
    const auto & vec = *rt.vec;
    const int64_t H = cur->ne[0];
    const int64_t T = cur->ne[1];
    if (H != static_cast<int64_t>(vec.width) || T <= 0) {
        return cur;
    }

    const auto row_pos = active_row_positions(ubatch, T);

    // 0. GLP v6 prompt-latched gate evaluation BEFORE steering at vec.gate_layer (residual_stream_post_layer only)
    if (site == LLAMA_GLP_SITE_RESIDUAL && vec.has_gate && vec.t_gate && !rt.gate_latched && il == vec.gate_layer && rt.gate_eval_pos >= 0 && !row_pos.empty()) {
        int32_t g_idx = -1;
        for (size_t i = 0; i < row_pos.size(); ++i) {
            if (row_pos[i] == rt.gate_eval_pos) {
                g_idx = static_cast<int32_t>(i);
                break;
            }
        }
        if (g_idx >= 0 && g_idx < T) {
            ggml_tensor * cur_c = ggml_is_contiguous(cur) ? cur : ggml_cont(ctx0, cur);
            ggml_tensor * h_g   = ggml_view_2d(ctx0, cur_c, H, 1, cur_c->nb[1], size_t(g_idx) * cur_c->nb[1]);
            ggml_tensor * g_dot = ggml_mul_mat(ctx0, vec.t_gate, h_g); // [1, 1]
            ggml_tensor * g = nullptr;
            if (vec.gate_beta == 0.0f) {
                g = ggml_step(ctx0, ggml_scale_bias(ctx0, g_dot, 1.0f, -vec.gate_bias));
            } else {
                ggml_tensor * z = ggml_clamp(
                        ctx0,
                        ggml_scale_bias(ctx0, g_dot, vec.gate_beta, -vec.gate_beta * vec.gate_bias),
                        -60.0f, 60.0f);
                g = ggml_sigmoid(ctx0, z);
            }
            // Snap < gate_floor -> 0.0 and > gate_ceil -> 1.0
            if (vec.gate_floor > 0.0f) {
                ggml_tensor * below = ggml_step(ctx0, ggml_scale_bias(ctx0, g, -1.0f, vec.gate_floor));
                ggml_tensor * keep  = ggml_scale_bias(ctx0, below, -1.0f, 1.0f);
                g = ggml_mul(ctx0, g, keep);
            }
            if (vec.gate_ceil < 1.0f) {
                ggml_tensor * above = ggml_step(ctx0, ggml_scale_bias(ctx0, g, 1.0f, -vec.gate_ceil));
                ggml_tensor * keep  = ggml_scale_bias(ctx0, above, -1.0f, 1.0f);
                g = ggml_add(ctx0, ggml_mul(ctx0, g, keep), above);
            }
            ggml_format_name(g, "glp.gate_out.%d", il);
            t_gate_io = g;
            if (res) {
                res->t_glp_gate = g;
            }
        }
    }

    // Check if this vector targets this hook site and steers this layer
    if (vec.hook_site != site) {
        return cur;
    }
    const auto * op = vec.find_layer(il);
    if (!op) {
        return cur;
    }

    // If gated and neither in-graph gate nor non-zero latched gate is active -> exact bitwise stock bypass!
    const bool use_graph_gate = (t_gate_io != nullptr);
    if (!use_graph_gate && rt.gate_scale == 0.0f) {
        return cur;
    }

    // GLP v5 decode_only position gating
    bool need_pos_mask = false;
    std::vector<float> mask_vals;
    if (rt.steer_from_pos >= 0 && !row_pos.empty()) {
        size_t n_active = 0;
        mask_vals.resize(row_pos.size(), 0.0f);
        for (size_t i = 0; i < row_pos.size(); ++i) {
            if (row_pos[i] >= rt.steer_from_pos) {
                mask_vals[i] = 1.0f;
                ++n_active;
            }
        }
        if (n_active == 0) {
            // Pure unsteered prefill chunk (0..T-2) -> bitwise stock no-op!
            return cur;
        }
        need_pos_mask = (n_active < row_pos.size());
    }

    ggml_tensor * pos_mask = nullptr;
    if (need_pos_mask) {
        if (t_pos_mask_io && t_pos_mask_io->ne[1] == T) {
            pos_mask = t_pos_mask_io;
        } else {
            ggml_tensor * tm = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 1, T);
            ggml_format_name(tm, "glp.pos_mask.%d", il);
            ggml_set_input(tm);
            if (res) {
                res->add_input(std::make_unique<llm_graph_input_glp_mask>(tm, std::move(mask_vals)));
            }
            if (!t_pos_mask_io) {
                t_pos_mask_io = tm;
            }
            pos_mask = tm;
        }
    }

    // Additive mode: cur <- cur + gate * pos_mask * add_delta
    if (vec.mode == LLAMA_GLP_MODE_ADD) {
        ggml_tensor * delta = op->t_add_delta; // [H, 1]
        if (use_graph_gate) {
            delta = ggml_mul(ctx0, delta, t_gate_io);
        } else if (rt.gate_scale != 1.0f) {
            delta = ggml_scale(ctx0, delta, rt.gate_scale);
        }
        if (pos_mask) {
            // Broadcast delta [H, 1] * pos_mask [1, T] -> [H, T]
            ggml_tensor * zeros = ggml_scale(ctx0, cur, 0.0f);
            ggml_tensor * d_full = ggml_mul(ctx0, ggml_add(ctx0, zeros, delta), pos_mask);
            return ggml_add(ctx0, cur, d_full);
        }
        return ggml_add(ctx0, cur, delta);
    }

    // Projective mode: cur <- cur - V^T @ (alphas * gate * pos_mask * mod * phi(W @ cur - b))
    ggml_tensor * cur_c = ggml_is_contiguous(cur) ? cur : ggml_cont(ctx0, cur);

    // 1. Read projection c = W @ cur -> [rank, T]
    ggml_tensor * c = ggml_mul_mat(ctx0, op->t_W, cur_c);
    if (op->t_biases) {
        c = ggml_sub(ctx0, c, op->t_biases);
    }

    // 2. Half-space ReLU + tau + smooth rational response_knee
    if (vec.clamp == LLAMA_GLP_CLAMP_RELU) {
        if (op->tau > 0.0f) {
            c = ggml_scale_bias(ctx0, c, 1.0f, -op->tau);
        }
        c = ggml_relu(ctx0, c);
        if (op->knee > 0.0f) {
            ggml_tensor * denom = ggml_scale_bias(ctx0, c, 1.0f, op->knee);
            c = ggml_mul(ctx0, c, ggml_div(ctx0, c, denom));
        }
    }

    // 3. GLP v6 per-token multiplicative modulator mod.<L>
    if (op->t_mod) {
        ggml_tensor * m = ggml_mul_mat(ctx0, op->t_mod, cur_c); // [1, T]
        if (vec.mod_beta == 0.0f) {
            m = ggml_step(ctx0, ggml_scale_bias(ctx0, m, 1.0f, -op->mod_bias));
        } else {
            ggml_tensor * mz = ggml_clamp(
                    ctx0,
                    ggml_scale_bias(ctx0, m, vec.mod_beta, -vec.mod_beta * op->mod_bias),
                    -60.0f, 60.0f);
            m = ggml_sigmoid(ctx0, mz);
        }
        c = ggml_mul(ctx0, c, m);
    }

    // 4. Effective alphas, prompt-latched gate, and decode_only position mask
    c = ggml_mul(ctx0, c, op->t_alphas); // [rank, T] * [rank, 1]
    if (use_graph_gate) {
        c = ggml_mul(ctx0, c, t_gate_io); // [rank, T] * [1, 1]
    } else if (rt.gate_scale != 1.0f) {
        c = ggml_scale(ctx0, c, rt.gate_scale);
    }
    if (pos_mask) {
        c = ggml_mul(ctx0, c, pos_mask); // [rank, T] * [1, T]
    }

    // 5. Write subtraction: out = cur - V^T @ c
    ggml_tensor * delta = ggml_mul_mat(ctx0, op->t_V_T, c); // [H, T]
    ggml_tensor * out   = ggml_sub(ctx0, cur_c, delta);

    // 6. GLP v5 norm preservation (exact 1.0f on zero-edit rows and ||.|| <= 1e-6)
    if (vec.preserve_norm) {
        ggml_tensor * old_sq = ggml_sum_rows(ctx0, ggml_sqr(ctx0, cur_c)); // [1, T]
        ggml_tensor * new_sq = ggml_sum_rows(ctx0, ggml_sqr(ctx0, out));   // [1, T]
        ggml_tensor * c_sq   = ggml_sum_rows(ctx0, ggml_sqr(ctx0, c));     // [1, T]

        ggml_tensor * ok_old  = ggml_step(ctx0, ggml_scale_bias(ctx0, old_sq, 1.0f, -1e-12f));
        ggml_tensor * ok_new  = ggml_step(ctx0, ggml_scale_bias(ctx0, new_sq, 1.0f, -1e-12f));
        ggml_tensor * ok_edit = ggml_step(ctx0, c_sq);
        ggml_tensor * do_s    = ggml_mul(ctx0, ggml_mul(ctx0, ok_old, ok_new), ok_edit);
        ggml_tensor * inv_s   = ggml_scale_bias(ctx0, do_s, -1.0f, 1.0f);

        ggml_tensor * safe_old = ggml_add(ctx0, ggml_mul(ctx0, old_sq, do_s), inv_s);
        ggml_tensor * safe_new = ggml_add(ctx0, ggml_mul(ctx0, new_sq, do_s), inv_s);
        ggml_tensor * scale    = ggml_div(ctx0, ggml_sqrt(ctx0, safe_old), ggml_sqrt(ctx0, safe_new));
        out = ggml_mul(ctx0, out, scale);
    }

    return out;
}

void llama_glp_build_capture(
        ggml_context             * ctx0,
        llm_graph_result         * res,
        const llama_ubatch       & ubatch,
        ggml_tensor              * cur,
        int32_t                    il,
        const llama_capture_plan & plan,
        ggml_tensor             *& t_cap_rows_io,
        llama_glp_hook_site        site) {
    if (!res || !cur || !ubatch.pos || !plan.wants_site_layer(site, il)) {
        return;
    }
    const int64_t T = cur->ne[1];
    const bool is_full_ubatch = (T == static_cast<int64_t>(ubatch.n_tokens));
    const auto row_pos = active_row_positions(ubatch, T);
    if (row_pos.empty()) {
        return;
    }

    std::vector<int32_t> local_rows;
    std::vector<int32_t> matched_pos;
    for (size_t i = 0; i < row_pos.size(); ++i) {
        const int32_t p = row_pos[i];
        if (std::binary_search(plan.global_positions.begin(), plan.global_positions.end(), p)) {
            local_rows.push_back(static_cast<int32_t>(i));
            matched_pos.push_back(p);
        }
    }
    if (local_rows.empty()) {
        return;
    }

    ggml_tensor * tr = nullptr;
    if (is_full_ubatch && t_cap_rows_io) {
        tr = t_cap_rows_io;
    } else {
        tr = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, static_cast<int64_t>(local_rows.size()));
        ggml_format_name(tr, "glp.cap_rows.%d", il);
        ggml_set_input(tr);
        res->add_input(std::make_unique<llm_graph_input_glp_cap_rows>(tr, std::move(local_rows)));
        if (is_full_ubatch) {
            t_cap_rows_io = tr;
        }
    }

    ggml_tensor * cur_c = ggml_is_contiguous(cur) ? cur : ggml_cont(ctx0, cur);
    ggml_tensor * cap   = ggml_get_rows(ctx0, cur_c, tr); // [D, n_cap] F32
    ggml_format_name(cap, "glp.cap.s%d.%d", static_cast<int32_t>(site), il);
    res->t_glp_captures.push_back({ il, static_cast<int32_t>(site), cap, std::move(matched_pos) });
}
