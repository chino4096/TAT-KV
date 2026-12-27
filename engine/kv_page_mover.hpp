#pragma once

// Mini-engine Stage 0/1: GPU<->RAM KV Page Mover & Tensor Discovery (`kv_page_mover.hpp`)
//
// Uses ONLY public ggml / ggml-backend C APIs (`ggml_backend_tensor_get`,
// `ggml_backend_tensor_set`, `ggml_validate_row_data`, `ggml_is_contiguous`, `ggml_nbytes`).
//
// Responsibilities:
//   1. Unwrap backend-prefixed tensor names (`ROCm0#attn_inp_k_idxs#0` -> `attn_inp_k_idxs`)
//      and follow `view_src` chains to persistent KV storage roots (`cache_k_l<il>`, `cache_v_l<il>`).
//   2. Register & validate all expected attention layers' `cache_k_l<il>` and `cache_v_l<il>`
//      tensors (Q4_0, non-transposed, `ne = [n_embd_gqa, kv_size, 1, 1]`, `nb[1] == row_bytes`,
//      immutable pointer across batches).
//   3. Extract `attn_inp_k_idxs` / `attn_inp_v_idxs` from `GGML_OP_SET_ROWS` nodes dynamically
//      without hardcoding `src[]` slot order.
//   4. Copy evicted pages directly from GPU/backend KV storage to `ShelfRam` using coalesced
//      contiguous slot runs (`SlotRun`), validating every Q4_0 row (`ggml_validate_row_data`)
//      and optionally performing full GPU readback `memcmp` verification (first 2 + last evictions).
//   5. Stage 2/3 hook (`load_page_to_fetch_slot`): write a stored shelf page into a reserved
//      fetch slot `[fetch_slot_id * page_tokens .. +page_tokens)` via `ggml_backend_tensor_set`.

#include <ggml.h>
#include <ggml-backend.h>

#include <cstdint>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

#include "kv_slot_tracker.hpp"
#include "shelf_ram.hpp"
#include "gpu_batch_writer.hpp"

namespace x15_mini {

// Unwrap `<backend>#<orig_name>#<copy_idx>` or `<backend>#<orig_name>` to `<orig_name>`.
inline std::string unwrap_backend_tensor_name(const char * raw) {
    if (!raw || raw[0] == '\0') {
        return {};
    }
    std::string s(raw);
    const size_t h1 = s.find('#');
    if (h1 == std::string::npos) {
        return s;
    }
    const size_t h2 = s.find('#', h1 + 1u);
    if (h2 != std::string::npos && h2 > h1 + 1u) {
        return s.substr(h1 + 1u, h2 - (h1 + 1u));
    }
    return s.substr(h1 + 1u);
}

// Walk `view_src` pointers to the underlying storage root tensor (cycle-guarded).
inline struct ggml_tensor * resolve_storage_root(struct ggml_tensor * t) noexcept {
    struct ggml_tensor * cur = t;
    for (int depth = 0; cur != nullptr && cur->view_src != nullptr && depth < 16; depth++) {
        cur = cur->view_src;
    }
    return cur;
}

// Parse `cache_k_l<il>` or `cache_v_l<il>` from an unwrapped tensor name.
inline bool parse_kv_cache_tensor_name(
    const std::string & unwrapped_name,
    bool & is_k_out,
    int32_t & layer_id_out
) {
    is_k_out = false;
    layer_id_out = -1;
    const bool starts_k = (unwrapped_name.size() > 9u && unwrapped_name.compare(0, 9, "cache_k_l") == 0);
    const bool starts_v = (unwrapped_name.size() > 9u && unwrapped_name.compare(0, 9, "cache_v_l") == 0);
    if (!starts_k && !starts_v) {
        return false;
    }
    const std::string digits = unwrapped_name.substr(9u);
    if (digits.empty()) {
        return false;
    }
    int64_t val = 0;
    for (unsigned char ch : digits) {
        if (ch < '0' || ch > '9') {
            return false;
        }
        val = val * 10 + static_cast<int64_t>(ch - '0');
        if (val > 100000) {
            return false;
        }
    }
    is_k_out = starts_k;
    layer_id_out = static_cast<int32_t>(val);
    return true;
}

// Classify a raw storage-root tensor name for persistent KV cache (`cache_k_l<il>` / `cache_v_l<il>`).
// NEVER unwraps scheduler temporary backend copies containing '#' (e.g. `ROCm0#cache_k_l3#0`):
//   +1 => valid persistent KV cache root tensor (`is_k_out` and `layer_id_out` populated)
//   -1 => scheduler temporary copy of a KV cache tensor (contains '#') -> CALLER MUST FAIL CLOSED
//    0 => unrelated tensor name
inline int classify_kv_cache_root_name(
    const char * raw_name,
    bool & is_k_out,
    int32_t & layer_id_out
) {
    is_k_out = false;
    layer_id_out = -1;
    if (!raw_name || raw_name[0] == '\0') {
        return 0;
    }
    if (std::strchr(raw_name, '#') == nullptr) {
        return parse_kv_cache_tensor_name(std::string(raw_name), is_k_out, layer_id_out) ? 1 : 0;
    }
    const std::string uname = unwrap_backend_tensor_name(raw_name);
    if (parse_kv_cache_tensor_name(uname, is_k_out, layer_id_out)) {
        return -1;
    }
    return 0;
}

// Validate a KV cache buffer's backend device against the requested `--device`.
// Pure helper so `--self-test` can verify device & host-vs-GPU rejection without a model.
inline bool validate_kv_buffer_device(
    bool is_host,
    const char * dev_name,
    const std::string & expected_dev,
    bool require_non_host,
    std::string & err
) {
    if (expected_dev.empty()) {
        return true;
    }
    if (require_non_host) {
        if (is_host) {
            err = "KV_DEVICE_MISMATCH: expected non-host device '" + expected_dev +
                  "' but KV buffer is host memory";
            return false;
        }
        if (!dev_name || expected_dev != dev_name) {
            err = "KV_DEVICE_MISMATCH: expected device '" + expected_dev +
                  "' got='" + std::string(dev_name ? dev_name : "<null>") + "'";
            return false;
        }
        return true;
    }
    if (!is_host) {
        err = "KV_DEVICE_MISMATCH: expected host/CPU buffer for device '" + expected_dev +
              "' but KV buffer is non-host (dev='" + std::string(dev_name ? dev_name : "<null>") + "')";
        return false;
    }
    if (dev_name && dev_name[0] != '\0' && expected_dev != dev_name) {
        err = "KV_DEVICE_MISMATCH: expected device '" + expected_dev +
              "' got='" + std::string(dev_name) + "'";
        return false;
    }
    return true;
}

// Inspect a `GGML_OP_SET_ROWS` node and locate its persistent `cache_k_l<il>` / `cache_v_l<il>`
// root tensor (rejecting `#` scheduler temporary copies fail-closed via `err`) AND its
// `GGML_TYPE_I64` index tensor (`attn_inp_k_idxs` or `attn_inp_v_idxs`).
inline bool inspect_set_rows_node(
    struct ggml_tensor * t,
    struct ggml_tensor * & root_cache_out,
    bool & is_k_out,
    int32_t & layer_id_out,
    struct ggml_tensor * & idxs_tensor_out,
    std::string & idxs_unwrapped_name_out,
    std::string & err
) {
    root_cache_out = nullptr;
    is_k_out = false;
    layer_id_out = -1;
    idxs_tensor_out = nullptr;
    idxs_unwrapped_name_out.clear();
    err.clear();

    if (!t || t->op != GGML_OP_SET_ROWS) {
        return false;
    }

    auto try_cache_candidate = [&](struct ggml_tensor * cand) -> bool {
        if (root_cache_out || !cand) return true;
        struct ggml_tensor * root = resolve_storage_root(cand);
        if (!root) return true;
        bool is_k = false;
        int32_t il = -1;
        const int cls = classify_kv_cache_root_name(root->name, is_k, il);
        if (cls < 0) {
            err = "KV_TEMP_COPY_FORBIDDEN: SET_ROWS references scheduler temporary copy tensor '" +
                  std::string(root->name) + "' instead of persistent KV cache";
            return false;
        }
        if (cls > 0) {
            root_cache_out = root;
            is_k_out = is_k;
            layer_id_out = il;
        }
        return true;
    };

    if (!try_cache_candidate(t->view_src)) {
        return false;
    }
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        struct ggml_tensor * s = t->src[i];
        if (!s) continue;
        if (!try_cache_candidate(s)) {
            return false;
        }
        if (!idxs_tensor_out && s->type == GGML_TYPE_I64) {
            const std::string uname = unwrap_backend_tensor_name(s->name);
            if (uname == "attn_inp_k_idxs" || uname == "attn_inp_v_idxs") {
                idxs_tensor_out = s;
                idxs_unwrapped_name_out = uname;
            }
        }
    }
    return (root_cache_out != nullptr) || (idxs_tensor_out != nullptr);
}

struct KvTensorTable {
    std::vector<int32_t> expected_layers;
    std::unordered_map<int32_t, size_t> layer_to_slot;
    uint32_t kv_size = 0u;
    int64_t expected_ne0_k = 0;
    int64_t expected_ne0_v = 0;
    uint32_t k_row_bytes = 0u;
    uint32_t v_row_bytes = 0u;

    std::vector<struct ggml_tensor *> cache_k;
    std::vector<struct ggml_tensor *> cache_v;
    size_t discovered_k_count = 0u;
    size_t discovered_v_count = 0u;

    // Optional backend device verification (enabled from `--device` + `--ngl`)
    std::string expected_device_name;
    bool require_device_match = false;
    bool require_non_host_buffer = false;

    void set_expected_device(const std::string & device_name, bool require_non_host) {
        expected_device_name = device_name;
        require_device_match = !device_name.empty();
        require_non_host_buffer = require_non_host;
    }

    bool init(
        const std::vector<int32_t> & attn_layers,
        uint32_t kv_sz,
        int64_t ne0_k,
        int64_t ne0_v,
        uint32_t k_rb,
        uint32_t v_rb,
        std::string & err
    ) {
        if (attn_layers.empty() || kv_sz == 0u || ne0_k <= 0 || ne0_v <= 0 || k_rb == 0u || v_rb == 0u) {
            err = "KvTensorTable::init: invalid geometry";
            return false;
        }
        expected_layers = attn_layers;
        layer_to_slot.clear();
        for (size_t i = 0; i < attn_layers.size(); i++) {
            if (!layer_to_slot.emplace(attn_layers[i], i).second) {
                err = "KvTensorTable::init: duplicate attention layer " + std::to_string(attn_layers[i]);
                return false;
            }
        }
        kv_size = kv_sz;
        expected_ne0_k = ne0_k;
        expected_ne0_v = ne0_v;
        k_row_bytes = k_rb;
        v_row_bytes = v_rb;
        cache_k.assign(attn_layers.size(), nullptr);
        cache_v.assign(attn_layers.size(), nullptr);
        discovered_k_count = 0u;
        discovered_v_count = 0u;
        expected_device_name.clear();
        require_device_match = false;
        require_non_host_buffer = false;
        return true;
    }

    bool is_complete() const noexcept {
        return !expected_layers.empty() &&
               discovered_k_count == expected_layers.size() &&
               discovered_v_count == expected_layers.size();
    }

    uint64_t total_kv_bytes() const noexcept {
        uint64_t total = 0ull;
        for (size_t i = 0; i < expected_layers.size(); i++) {
            if (cache_k[i]) total += static_cast<uint64_t>(ggml_nbytes(cache_k[i]));
            if (cache_v[i]) total += static_cast<uint64_t>(ggml_nbytes(cache_v[i]));
        }
        return total;
    }

    bool register_or_verify_tensor(
        struct ggml_tensor * root,
        bool is_k,
        int32_t layer_id,
        std::string & err
    ) {
        if (!root) {
            err = "KvTensorTable: null root cache tensor";
            return false;
        }
        if (std::strchr(root->name, '#') != nullptr) {
            err = "KV_TEMP_COPY_FORBIDDEN: refusing to register temporary backend copy tensor '" +
                  std::string(root->name) + "'";
            return false;
        }
        const auto it = layer_to_slot.find(layer_id);
        if (it == layer_to_slot.end()) {
            err = "KvTensorTable: discovered unexpected KV attention layer=" + std::to_string(layer_id);
            return false;
        }
        const size_t slot = it->second;
        struct ggml_tensor * & dst = is_k ? cache_k[slot] : cache_v[slot];
        if (dst != nullptr) {
            if (dst != root) {
                err = std::string("KvTensorTable: storage root pointer changed for ") +
                      (is_k ? "cache_k_l" : "cache_v_l") + std::to_string(layer_id);
                return false;
            }
            return true;
        }

        // Strict geometry & type validation on first discovery
        const int64_t exp_ne0 = is_k ? expected_ne0_k : expected_ne0_v;
        const uint32_t exp_rb = is_k ? k_row_bytes : v_row_bytes;
        if (!root->buffer) {
            err = std::string("KvTensorTable: root tensor has null backend buffer for ") +
                  (is_k ? "cache_k_l" : "cache_v_l") + std::to_string(layer_id);
            return false;
        }
        if (require_device_match) {
            ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(root->buffer);
            ggml_backend_dev_t bdev = buft ? ggml_backend_buft_get_device(buft) : nullptr;
            const char * dev_name = bdev ? ggml_backend_dev_name(bdev) : nullptr;
            const bool is_host = ggml_backend_buffer_is_host(root->buffer);
            if (!validate_kv_buffer_device(is_host, dev_name, expected_device_name, require_non_host_buffer, err)) {
                err = std::string("KvTensorTable(") + (is_k ? "cache_k_l" : "cache_v_l") +
                      std::to_string(layer_id) + "): " + err;
                return false;
            }
        }
        if (root->type != GGML_TYPE_Q4_0) {
            err = std::string("KvTensorTable: expected GGML_TYPE_Q4_0 for ") +
                  (is_k ? "cache_k_l" : "cache_v_l") + std::to_string(layer_id) +
                  " got=" + std::to_string(static_cast<int>(root->type));
            return false;
        }
        if (root->ne[0] != exp_ne0 ||
            root->ne[1] != static_cast<int64_t>(kv_size) ||
            root->ne[2] != 1 ||
            root->ne[3] != 1) {
            err = std::string("KvTensorTable: unexpected shape for ") +
                  (is_k ? "cache_k_l" : "cache_v_l") + std::to_string(layer_id) +
                  " got=[" + std::to_string(root->ne[0]) + "," + std::to_string(root->ne[1]) + "," +
                  std::to_string(root->ne[2]) + "," + std::to_string(root->ne[3]) + "] expected=[" +
                  std::to_string(exp_ne0) + "," + std::to_string(kv_size) + ",1,1]";
            return false;
        }
        if (root->nb[1] != static_cast<size_t>(exp_rb) || !ggml_is_contiguous(root)) {
            err = std::string("KvTensorTable: unexpected stride/contiguity for ") +
                  (is_k ? "cache_k_l" : "cache_v_l") + std::to_string(layer_id) +
                  " nb[1]=" + std::to_string(root->nb[1]) + " expected=" + std::to_string(exp_rb);
            return false;
        }
        const size_t exp_bytes = static_cast<size_t>(kv_size) * static_cast<size_t>(exp_rb);
        if (ggml_nbytes(root) != exp_bytes) {
            err = std::string("KvTensorTable: ggml_nbytes mismatch for ") +
                  (is_k ? "cache_k_l" : "cache_v_l") + std::to_string(layer_id);
            return false;
        }

        dst = root;
        if (is_k) {
            discovered_k_count++;
        } else {
            discovered_v_count++;
        }
        return true;
    }
};

// Gather one logical page's K & V across all attention layers from backend storage tensors
// using coalesced `SlotRun` transfers into a flat host page buffer (`buf.size() == shelf.page_bytes()`).
// Caller MUST have synchronized the context (`llama_synchronize(ctx)`) before calling!
template <typename ShelfT>
inline bool read_page_from_backend(
    const KvTensorTable & tensors,
    const std::vector<SlotRun> & runs,
    const ShelfT & shelf,
    std::vector<uint8_t> & page_buf_out,
    uint64_t & bytes_read_out,
    std::string & err
) {
    bytes_read_out = 0ull;
    if (!tensors.is_complete()) {
        err = "read_page_from_backend: KvTensorTable is incomplete";
        return false;
    }
    if (tensors.expected_layers.size() != static_cast<size_t>(shelf.n_layers()) ||
        tensors.k_row_bytes != shelf.k_row_bytes() ||
        tensors.v_row_bytes != shelf.v_row_bytes()) {
        err = "read_page_from_backend: tensor table / shelf geometry mismatch";
        return false;
    }
    uint32_t total_toks = 0u;
    for (const auto & r : runs) {
        if (r.count == 0u ||
            static_cast<uint64_t>(r.slot_start) + static_cast<uint64_t>(r.count) >
                static_cast<uint64_t>(tensors.kv_size) ||
            static_cast<uint64_t>(r.page_tok_offset) + static_cast<uint64_t>(r.count) >
                static_cast<uint64_t>(shelf.page_tokens())) {
            err = "read_page_from_backend: SlotRun out of bounds";
            return false;
        }
        total_toks += r.count;
    }
    if (total_toks != shelf.page_tokens()) {
        err = "read_page_from_backend: SlotRun token sum=" + std::to_string(total_toks) +
              " != page_tokens=" + std::to_string(shelf.page_tokens());
        return false;
    }

    page_buf_out.resize(shelf.page_bytes());
    const size_t k_rb = static_cast<size_t>(tensors.k_row_bytes);
    const size_t v_rb = static_cast<size_t>(tensors.v_row_bytes);
    const size_t n_layers = tensors.expected_layers.size();

    for (size_t ls = 0; ls < n_layers; ls++) {
        uint8_t * k_dst_base = page_buf_out.data() + shelf.layer_k_offset_in_page(static_cast<uint32_t>(ls));
        uint8_t * v_dst_base = page_buf_out.data() + shelf.layer_v_offset_in_page(static_cast<uint32_t>(ls));
        const struct ggml_tensor * tk = tensors.cache_k[ls];
        const struct ggml_tensor * tv = tensors.cache_v[ls];

        for (const auto & r : runs) {
            const size_t k_src_off = static_cast<size_t>(r.slot_start) * k_rb;
            const size_t k_dst_off = static_cast<size_t>(r.page_tok_offset) * k_rb;
            const size_t k_len = static_cast<size_t>(r.count) * k_rb;
            ggml_backend_tensor_get(tk, k_dst_base + k_dst_off, k_src_off, k_len);

            const size_t v_src_off = static_cast<size_t>(r.slot_start) * v_rb;
            const size_t v_dst_off = static_cast<size_t>(r.page_tok_offset) * v_rb;
            const size_t v_len = static_cast<size_t>(r.count) * v_rb;
            ggml_backend_tensor_get(tv, v_dst_base + v_dst_off, v_src_off, v_len);

            bytes_read_out += static_cast<uint64_t>(k_len + v_len);
        }

        if (!ggml_validate_row_data(GGML_TYPE_Q4_0, k_dst_base, shelf.k_page_bytes())) {
            err = "read_page_from_backend: Q4_0 validation failed on K layer=" +
                  std::to_string(tensors.expected_layers[ls]);
            return false;
        }
        if (!ggml_validate_row_data(GGML_TYPE_Q4_0, v_dst_base, shelf.v_page_bytes())) {
            err = "read_page_from_backend: Q4_0 validation failed on V layer=" +
                  std::to_string(tensors.expected_layers[ls]);
            return false;
        }
    }
    return true;
}

// Copy one logical page from backend KV storage into `ShelfRam`, with optional independent GPU
// readback `memcmp` verification (used on the first 2 eviction events and the final eviction event).
template <typename ShelfT>
inline bool evict_page_to_shelf(
    const KvSlotTracker & tracker,
    const KvTensorTable & tensors,
    ShelfT & shelf,
    uint32_t page_id,
    bool do_readback_verify,
    std::vector<uint8_t> & scratch_copy_buf,
    std::vector<uint8_t> & scratch_verify_buf,
    uint64_t & bytes_copied_out,
    std::string & err
) {
    bytes_copied_out = 0ull;
    std::vector<SlotRun> runs;
    if (!tracker.collect_page_slot_runs(page_id, shelf.page_tokens(), runs, err)) {
        return false;
    }
    if (!read_page_from_backend(tensors, runs, shelf, scratch_copy_buf, bytes_copied_out, err)) {
        err = "evict_page_to_shelf(page=" + std::to_string(page_id) + "): " + err;
        return false;
    }
    if (!shelf.store_page(page_id, scratch_copy_buf.data(), scratch_copy_buf.size(), err)) {
        return false;
    }
    if (do_readback_verify) {
        uint64_t rb_bytes = 0ull;
        if (!read_page_from_backend(tensors, runs, shelf, scratch_verify_buf, rb_bytes, err)) {
            err = "evict_page_to_shelf readback(page=" + std::to_string(page_id) + "): " + err;
            return false;
        }
        if (rb_bytes != bytes_copied_out) {
            err = "evict_page_to_shelf readback byte count mismatch for page=" + std::to_string(page_id);
            return false;
        }
        if (!shelf.verify_page_bytes(page_id, scratch_verify_buf.data(), scratch_verify_buf.size(), err)) {
            return false;
        }
    }
    return true;
}

// Verify `GpuBatchWriter` has no pending async transfers before GPU readback or `llama_decode`.
inline bool check_copy_writer_flushed(
    const x15_copy::GpuBatchWriter * writer,
    const char * where,
    std::string & err
) {
    if (writer != nullptr && writer->has_pending()) {
        err = std::string("COPY_BATCH_PENDING_BEFORE_") + (where ? where : "USE") +
              ": GpuBatchWriter has unflushed transfers";
        return false;
    }
    return true;
}

// Resolve the single backend device hosting all persistent KV cache tensors in `tensors`.
// Fails closed if `tensors` is incomplete, any tensor lacks a backend buffer, a host tensor
// cannot locate the CPU device, or KV tensors span multiple distinct backend devices.
inline bool resolve_kv_tensors_device(
    const KvTensorTable & tensors,
    ggml_backend_dev_t & dev_out,
    std::string & err
) {
    dev_out = nullptr;
    err.clear();
    if (!tensors.is_complete()) {
        err = "resolve_kv_tensors_device: KvTensorTable incomplete";
        return false;
    }
    ggml_backend_dev_t chosen = nullptr;
    for (size_t ls = 0u; ls < tensors.expected_layers.size(); ++ls) {
        const struct ggml_tensor * kv_pair[2] = {tensors.cache_k[ls], tensors.cache_v[ls]};
        for (int ki = 0; ki < 2; ++ki) {
            const struct ggml_tensor * t = kv_pair[ki];
            if (!t || !t->buffer) {
                err = "resolve_kv_tensors_device: null KV tensor or buffer at layer_slot=" +
                      std::to_string(ls);
                return false;
            }
            ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(t->buffer);
            ggml_backend_dev_t t_dev = buft ? ggml_backend_buft_get_device(buft) : nullptr;
            if (t_dev == nullptr) {
                if (ggml_backend_buffer_is_host(t->buffer)) {
                    t_dev = ggml_backend_dev_by_name("CPU");
                }
                if (t_dev == nullptr) {
                    err = "resolve_kv_tensors_device: unable to resolve backend device for KV tensor at layer_slot=" +
                          std::to_string(ls);
                    return false;
                }
            }
            if (chosen == nullptr) {
                chosen = t_dev;
            } else if (t_dev != chosen) {
                err = "resolve_kv_tensors_device: KV cache tensors span multiple backend devices";
                return false;
            }
        }
    }
    if (chosen == nullptr) {
        err = "resolve_kv_tensors_device: no KV tensors present";
        return false;
    }
    dev_out = chosen;
    return true;
}

// Stage 2/3/5 helper: validate Q4_0 K & V pointers directly (e.g. delivered by `PoolShelf::fetch`)
// and write them into reserved physical fetch slot `[fetch_slot_id * page_tokens .. +page_tokens)`.
// When `copy_writer != nullptr`, enqueues K and V via `copy_writer->put(...)` (caller MUST flush);
// otherwise performs the legacy synchronous `ggml_backend_tensor_set`.
inline bool load_layer_kv_ptrs_to_fetch_slot(
    KvTensorTable & tensors,
    uint32_t layer_slot,
    const uint8_t * k_src,
    const uint8_t * v_src,
    size_t k_page_bytes,
    size_t v_page_bytes,
    uint32_t page_tokens,
    uint32_t fetch_slot_id,
    uint32_t reserved_fetch_pages,
    std::string & err,
    x15_copy::GpuBatchWriter * copy_writer = nullptr
) {
    if (!tensors.is_complete()) {
        err = "load_layer_kv_ptrs_to_fetch_slot: KvTensorTable incomplete";
        return false;
    }
    if (layer_slot >= static_cast<uint32_t>(tensors.expected_layers.size())) {
        err = "load_layer_kv_ptrs_to_fetch_slot: layer_slot out of range";
        return false;
    }
    if (fetch_slot_id >= reserved_fetch_pages) {
        err = "load_layer_kv_ptrs_to_fetch_slot: fetch_slot_id out of reserved range";
        return false;
    }
    if (!k_src || !v_src ||
        k_page_bytes != static_cast<size_t>(page_tokens) * static_cast<size_t>(tensors.k_row_bytes) ||
        v_page_bytes != static_cast<size_t>(page_tokens) * static_cast<size_t>(tensors.v_row_bytes)) {
        err = "load_layer_kv_ptrs_to_fetch_slot: invalid K/V pointer or page byte size";
        return false;
    }
    if (!ggml_validate_row_data(GGML_TYPE_Q4_0, k_src, k_page_bytes) ||
        !ggml_validate_row_data(GGML_TYPE_Q4_0, v_src, v_page_bytes)) {
        err = "load_layer_kv_ptrs_to_fetch_slot: Q4_0 shelf integrity check failed";
        return false;
    }
    const size_t slot_tok_start = static_cast<size_t>(fetch_slot_id) * static_cast<size_t>(page_tokens);
    const size_t k_dst_off = slot_tok_start * static_cast<size_t>(tensors.k_row_bytes);
    const size_t v_dst_off = slot_tok_start * static_cast<size_t>(tensors.v_row_bytes);
    if (copy_writer != nullptr) {
        if (!copy_writer->put(tensors.cache_k[layer_slot], k_dst_off, k_src, k_page_bytes, err)) {
            err = "load_layer_kv_ptrs_to_fetch_slot(K put): " + err;
            return false;
        }
        if (!copy_writer->put(tensors.cache_v[layer_slot], v_dst_off, v_src, v_page_bytes, err)) {
            err = "load_layer_kv_ptrs_to_fetch_slot(V put): " + err;
            return false;
        }
        return true;
    }
    ggml_backend_tensor_set(tensors.cache_k[layer_slot], k_src, k_dst_off, k_page_bytes);
    ggml_backend_tensor_set(tensors.cache_v[layer_slot], v_src, v_dst_off, v_page_bytes);
    return true;
}

// Stage 2/3 helper: write one layer's K & V of a RAM-resident shelf page into a reserved
// physical fetch slot `[fetch_slot_id * page_tokens .. +page_tokens)` via `ggml_backend_tensor_set`.
template <typename ShelfT>
inline bool load_layer_page_to_fetch_slot(
    KvTensorTable & tensors,
    const ShelfT & shelf,
    uint32_t layer_slot,
    uint32_t page_id,
    uint32_t fetch_slot_id,
    uint32_t reserved_fetch_pages,
    std::string & err
) {
    const uint8_t * page_data = shelf.page_ptr(page_id);
    if (!page_data) {
        err = "load_layer_page_to_fetch_slot: page_id=" + std::to_string(page_id) + " not in RAM shelf";
        return false;
    }
    const uint8_t * k_src = page_data + shelf.layer_k_offset_in_page(layer_slot);
    const uint8_t * v_src = page_data + shelf.layer_v_offset_in_page(layer_slot);
    return load_layer_kv_ptrs_to_fetch_slot(
        tensors, layer_slot, k_src, v_src,
        shelf.k_page_bytes(), shelf.v_page_bytes(), shelf.page_tokens(),
        fetch_slot_id, reserved_fetch_pages, err);
}

}  // namespace x15_mini
