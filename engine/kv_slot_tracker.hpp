#pragma once

// Mini-engine Stage 0/1: Physical KV Slot Tracker (`kv_slot_tracker.hpp`)
//
// Pure C++17 (no llama.h / ggml.h dependency) so all tracking, prediction,
// coalescing, mask cross-check, and 48-GDN safety-guard logic can be exhaustively
// tested in `--self-test` without loading a model or DLL.
//
// Exact source-verified parity with frozen llama.cpp (`llama-kv-cache.cpp`):
//   - `llama_kv_cache::prepare` (L932): calls `find_slot(ubatch, /*cont=*/false)`
//   - `llama_kv_cache::find_slot` (L1165-1255):
//       if (head_cur > used + 2 * n_tokens) head_cur = 0;
//       cyclic scan for first `n_tokens` empty cells (`cont == false`, non-SWA).
//   - `llama_kv_cache::apply_ubatch` (L1280-1360):
//       marks each `idxs[i]` occupied with `(seq_id, pos[i])`, `v_head = idxs.back() + 1`.
//   - `llama_kv_cache::seq_rm` (L552-571):
//       removes cells matching `seq_id` and `p0 <= pos < p1`, sets `v_head = min(v_head, first_freed)`.
//   - `llama_memory_recurrent::seq_rm` (L250-296):
//       requires `0 <= p0 < p1 <= last_decoded_pos` so all 48 GDN recurrent layers remain a 100% no-op.

#include <algorithm>
#include <cstdint>
#include <limits>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace x15_mini {

constexpr uint16_t kMaskFp16PosZero = 0x0000u;
constexpr uint16_t kMaskFp16NegInf  = 0xFC00u;

struct KvCellState {
    bool occupied = false;
    int32_t seq_id = -1;
    int32_t pos = -1;
};

struct SlotRun {
    uint32_t slot_start = 0;
    uint32_t count = 0;
    uint32_t page_tok_offset = 0;
};

struct PosRange {
    int32_t p0 = 0;
    int32_t p1 = 0;  // half-open [p0, p1)
};

// Stage 7 (`e7`): occupied `seq_id = 0` cell record exported in strictly ascending
// physical slot order (`0 .. kv_size - 1`) matching `llama_kv_cache::state_write`.
struct CompactedCellRecord {
    uint32_t orig_slot = 0u;
    int32_t pos = -1;
};

class KvSlotTracker {
public:
    KvSlotTracker() = default;

    bool init(uint32_t kv_size, uint32_t reserved_fetch_slots, std::string & err) {
        if (kv_size == 0u) {
            err = "KvSlotTracker::init: kv_size must be > 0";
            return false;
        }
        if (reserved_fetch_slots >= kv_size) {
            err = "KvSlotTracker::init: reserved_fetch_slots (" + std::to_string(reserved_fetch_slots) +
                  ") must be < kv_size (" + std::to_string(kv_size) + ")";
            return false;
        }
        kv_size_ = kv_size;
        reserved_fetch_slots_ = reserved_fetch_slots;
        v_head_ = 0u;
        used_ = 0u;
        cells_.assign(kv_size, KvCellState{});
        seq0_pos_to_slot_.clear();
        seq0_pos_to_slot_.reserve(kv_size);
        return true;
    }

    void reset() {
        v_head_ = 0u;
        used_ = 0u;
        cells_.assign(kv_size_, KvCellState{});
        seq0_pos_to_slot_.clear();
    }

    uint32_t kv_size() const noexcept { return kv_size_; }
    uint32_t reserved_fetch_slots() const noexcept { return reserved_fetch_slots_; }
    uint32_t v_head() const noexcept { return v_head_; }
    uint32_t used() const noexcept { return used_; }
    uint32_t free_slots() const noexcept { return (kv_size_ >= used_) ? (kv_size_ - used_) : 0u; }
    size_t seq0_count() const noexcept { return seq0_pos_to_slot_.size(); }

    const std::vector<KvCellState> & cells() const noexcept { return cells_; }

    bool lookup_seq0_slot(int32_t pos, uint32_t & slot_out) const noexcept {
        const auto it = seq0_pos_to_slot_.find(pos);
        if (it == seq0_pos_to_slot_.end()) {
            return false;
        }
        slot_out = it->second;
        return true;
    }

    // Exact mirror of `llama_kv_cache::find_slot(ubatch, /*cont=*/false)` for single-stream non-SWA cache.
    bool predict_find_slot(
        uint32_t n_tokens,
        std::vector<int64_t> & predicted_idxs_out,
        std::string & err
    ) const {
        predicted_idxs_out.clear();
        if (kv_size_ == 0u) {
            err = "KvSlotTracker::predict_find_slot: tracker not initialized";
            return false;
        }
        if (n_tokens == 0u) {
            err = "KvSlotTracker::predict_find_slot: n_tokens must be > 0";
            return false;
        }
        if (n_tokens > kv_size_) {
            err = "KvSlotTracker::predict_find_slot: n_tokens=" + std::to_string(n_tokens) +
                  " exceeds kv_size=" + std::to_string(kv_size_);
            return false;
        }
        if (n_tokens > free_slots()) {
            err = "KvSlotTracker::predict_find_slot: insufficient free KV slots (need=" +
                  std::to_string(n_tokens) + ", free=" + std::to_string(free_slots()) +
                  ", used=" + std::to_string(used_) + ", kv_size=" + std::to_string(kv_size_) + ")";
            return false;
        }

        predicted_idxs_out.reserve(n_tokens);
        uint32_t head_cur = v_head_;
        // Exact condition from `llama-kv-cache.cpp:1174`:
        //   if (head_cur > cells.get_used() + 2 * n_tokens) head_cur = 0;
        const uint64_t rewind_thresh = static_cast<uint64_t>(used_) + 2ull * static_cast<uint64_t>(n_tokens);
        if (static_cast<uint64_t>(head_cur) > rewind_thresh) {
            head_cur = 0u;
        }

        uint32_t n_tested = 0u;
        while (true) {
            if (head_cur + 1u > kv_size_) {
                n_tested += (kv_size_ - head_cur);
                head_cur = 0u;
                continue;
            }
            const uint32_t idx = head_cur;
            head_cur++;
            n_tested++;

            if (!cells_[idx].occupied) {
                predicted_idxs_out.push_back(static_cast<int64_t>(idx));
            }
            if (predicted_idxs_out.size() == static_cast<size_t>(n_tokens)) {
                break;
            }
            if (n_tested >= kv_size_) {
                err = "KvSlotTracker::predict_find_slot: cyclic scan exhausted kv_size=" +
                      std::to_string(kv_size_) + " (found=" + std::to_string(predicted_idxs_out.size()) +
                      ", need=" + std::to_string(n_tokens) + ")";
                predicted_idxs_out.clear();
                return false;
            }
        }
        return true;
    }

    // Fail-closed 1-to-1 verification that engine-provided `attn_inp_k_idxs` matches our prediction,
    // followed by exact `apply_ubatch` state update.
    bool verify_and_commit_batch(
        int32_t seq_id,
        const std::vector<int32_t> & positions,
        const std::vector<int64_t> & predicted_idxs,
        const std::vector<int64_t> & actual_idxs,
        std::string & err
    ) {
        if (positions.empty()) {
            err = "KvSlotTracker::verify_and_commit_batch: empty positions";
            return false;
        }
        if (predicted_idxs.size() != positions.size() || actual_idxs.size() != positions.size()) {
            err = "KvSlotTracker::verify_and_commit_batch: vector size mismatch (pos=" +
                  std::to_string(positions.size()) + ", pred=" + std::to_string(predicted_idxs.size()) +
                  ", actual=" + std::to_string(actual_idxs.size()) + ")";
            return false;
        }
        for (size_t i = 0; i < positions.size(); i++) {
            if (actual_idxs[i] != predicted_idxs[i]) {
                err = "SLOT_TRACKER_MISMATCH: batch item=" + std::to_string(i) +
                      " seq_id=" + std::to_string(seq_id) +
                      " pos=" + std::to_string(positions[i]) +
                      " predicted_slot=" + std::to_string(predicted_idxs[i]) +
                      " actual_slot=" + std::to_string(actual_idxs[i]);
                return false;
            }
            if (actual_idxs[i] < 0 || static_cast<uint64_t>(actual_idxs[i]) >= static_cast<uint64_t>(kv_size_)) {
                err = "SLOT_TRACKER_OOB: actual_slot=" + std::to_string(actual_idxs[i]) +
                      " outside [0," + std::to_string(kv_size_) + ")";
                return false;
            }
            const uint32_t slot = static_cast<uint32_t>(actual_idxs[i]);
            if (cells_[slot].occupied) {
                err = "SLOT_TRACKER_COLLISION: slot=" + std::to_string(slot) +
                      " already occupied by seq_id=" + std::to_string(cells_[slot].seq_id) +
                      " pos=" + std::to_string(cells_[slot].pos);
                return false;
            }
            if (seq_id == 0 && slot < reserved_fetch_slots_) {
                err = "SLOT_TRACKER_FETCH_ZONE_BREACH: seq_id=0 placed into reserved fetch slot=" +
                      std::to_string(slot) + " (< " + std::to_string(reserved_fetch_slots_) + ")";
                return false;
            }
            if (seq_id == 0 && seq0_pos_to_slot_.find(positions[i]) != seq0_pos_to_slot_.end()) {
                err = "SLOT_TRACKER_DUP_POS: seq_id=0 pos=" + std::to_string(positions[i]) +
                      " already exists in tracker";
                return false;
            }
        }

        // Check no duplicates within `actual_idxs` itself and commit.
        for (size_t i = 0; i < positions.size(); i++) {
            const uint32_t slot = static_cast<uint32_t>(actual_idxs[i]);
            if (cells_[slot].occupied) {
                err = "SLOT_TRACKER_DUP_SLOT: duplicate slot=" + std::to_string(slot) + " inside single batch";
                return false;
            }
            cells_[slot].occupied = true;
            cells_[slot].seq_id = seq_id;
            cells_[slot].pos = positions[i];
            used_++;
            if (seq_id == 0) {
                seq0_pos_to_slot_.emplace(positions[i], slot);
            }
        }
        v_head_ = static_cast<uint32_t>(actual_idxs.back()) + 1u;
        return true;
    }

    // Independent mask cross-check during `cb_eval` (`ask == true` on `GGML_OP_FLASH_ATTN_EXT`):
    // At the time `cb_eval` executes, `llama_kv_cache::apply_ubatch` has ALREADY inserted the current
    // batch's tokens into `predicted_idxs[0..n_tokens-1]`, while our tracker holds the pre-batch state.
    // This verifies EVERY cell `(row r, col j)` in `mask[n_tokens, n_kv]` is strictly `0x0000` iff
    // the post-batch cell `j` belongs to `seq_id` with `pos <= batch_positions[r]`, else `0xFC00`.
    bool verify_against_kq_mask_pre_commit(
        const uint16_t * mask_f16,
        size_t n_kv,
        int32_t seq_id,
        const std::vector<int32_t> & batch_positions,
        const std::vector<int64_t> & batch_idxs,
        std::string & err
    ) const {
        if (!mask_f16) {
            err = "MASK_CROSSCHECK_FAIL: null mask_f16 pointer";
            return false;
        }
        if (batch_positions.empty() || batch_positions.size() != batch_idxs.size()) {
            err = "MASK_CROSSCHECK_FAIL: invalid batch_positions/batch_idxs";
            return false;
        }
        if (n_kv == 0u || n_kv > static_cast<size_t>(kv_size_)) {
            err = "MASK_CROSSCHECK_FAIL: n_kv=" + std::to_string(n_kv) +
                  " outside (0," + std::to_string(kv_size_) + "]";
            return false;
        }

        // Verify no occupied cell for `seq_id` (existing or newly added) falls at `slot >= n_kv`.
        for (size_t j = n_kv; j < static_cast<size_t>(kv_size_); j++) {
            if (cells_[j].occupied && cells_[j].seq_id == seq_id) {
                err = "MASK_CROSSCHECK_FAIL: occupied seq_id=" + std::to_string(seq_id) +
                      " cell at slot=" + std::to_string(j) + " >= n_kv=" + std::to_string(n_kv);
                return false;
            }
        }

        // Build post-batch cell view on `[0, n_kv)` (only O(n_kv) scratch).
        std::vector<uint8_t> same_seq(n_kv, static_cast<uint8_t>(0));
        std::vector<int32_t> cell_pos(n_kv, -1);
        for (size_t j = 0; j < n_kv; j++) {
            if (cells_[j].occupied && cells_[j].seq_id == seq_id) {
                same_seq[j] = 1u;
                cell_pos[j] = cells_[j].pos;
            }
        }
        for (size_t i = 0; i < batch_idxs.size(); i++) {
            if (batch_idxs[i] < 0 || static_cast<size_t>(batch_idxs[i]) >= n_kv) {
                err = "MASK_CROSSCHECK_FAIL: batch slot=" + std::to_string(batch_idxs[i]) +
                      " >= n_kv=" + std::to_string(n_kv);
                return false;
            }
            const size_t slot = static_cast<size_t>(batch_idxs[i]);
            same_seq[slot] = 1u;
            cell_pos[slot] = batch_positions[i];
        }

        for (size_t r = 0; r < batch_positions.size(); r++) {
            const int32_t q_pos = batch_positions[r];
            const uint16_t * row = mask_f16 + r * n_kv;
            for (size_t j = 0; j < n_kv; j++) {
                const uint16_t actual = row[j];
                if (actual != kMaskFp16PosZero && actual != kMaskFp16NegInf) {
                    err = "MASK_CROSSCHECK_FAIL: non-binary F16 mask value at row=" + std::to_string(r) +
                          " col=" + std::to_string(j) + " bits=" + std::to_string(actual);
                    return false;
                }
                const bool exp_vis = (same_seq[j] != 0u) && (cell_pos[j] <= q_pos);
                const uint16_t expected = exp_vis ? kMaskFp16PosZero : kMaskFp16NegInf;
                if (actual != expected) {
                    err = "MASK_CROSSCHECK_FAIL: mismatch at row=" + std::to_string(r) +
                          " q_pos=" + std::to_string(q_pos) + " slot=" + std::to_string(j) +
                          " expected=" + std::to_string(expected) + " actual=" + std::to_string(actual) +
                          " cell_same_seq=" + std::to_string(static_cast<int>(same_seq[j])) +
                          " cell_pos=" + std::to_string(cell_pos[j]);
                    return false;
                }
            }
        }
        return true;
    }

    // Guarded `seq_rm` validation + tracker update:
    //   Enforces `0 <= p0 < p1 <= last_decoded_pos` (strictly protecting all 48 GDN recurrent layers
    //   per `llama-memory-recurrent.cpp:250-296`, rejecting `p0 < 0`, `p1 < 0`, `p1 <= p0`, and `p1 > last_decoded_pos`).
    static bool validate_seq_rm_bounds(
        int32_t p0,
        int32_t p1,
        int32_t last_decoded_pos,
        std::string & err
    ) {
        if (last_decoded_pos < 0) {
            err = "SEQ_RM_GUARD_FAIL: last_decoded_pos=" + std::to_string(last_decoded_pos) + " < 0";
            return false;
        }
        if (p0 < 0) {
            err = "SEQ_RM_GUARD_FAIL: negative p0=" + std::to_string(p0) + " is forbidden";
            return false;
        }
        if (p1 < 0) {
            err = "SEQ_RM_GUARD_FAIL: negative p1=" + std::to_string(p1) +
                  " (open-ended [p0, inf) would destroy 48-GDN recurrent state)";
            return false;
        }
        if (p0 >= p1) {
            err = "SEQ_RM_GUARD_FAIL: empty/reversed range [" + std::to_string(p0) + "," +
                  std::to_string(p1) + ")";
            return false;
        }
        if (p1 > last_decoded_pos) {
            err = "SEQ_RM_GUARD_FAIL: p1=" + std::to_string(p1) + " > last_decoded_pos=" +
                  std::to_string(last_decoded_pos) + " (would touch 48-GDN recurrent tail cell)";
            return false;
        }
        return true;
    }

    bool apply_seq_rm(
        int32_t seq_id,
        int32_t p0,
        int32_t p1,
        int32_t last_decoded_pos,
        uint32_t & removed_count_out,
        std::string & err
    ) {
        removed_count_out = 0u;
        if (!validate_seq_rm_bounds(p0, p1, last_decoded_pos, err)) {
            return false;
        }
        if (seq_id < 0) {
            err = "SEQ_RM_GUARD_FAIL: seq_id < 0 is forbidden (would affect fetch-slot seq_id=1)";
            return false;
        }

        uint32_t new_head = kv_size_;
        uint32_t removed = 0u;
        for (uint32_t i = 0; i < kv_size_; i++) {
            auto & c = cells_[i];
            if (!c.occupied || c.seq_id != seq_id) {
                continue;
            }
            if (c.pos >= p0 && c.pos < p1) {
                if (seq_id == 0) {
                    seq0_pos_to_slot_.erase(c.pos);
                }
                c.occupied = false;
                c.seq_id = -1;
                c.pos = -1;
                used_--;
                removed++;
                if (new_head == kv_size_) {
                    new_head = i;
                }
            }
        }
        if (new_head != kv_size_ && new_head < v_head_) {
            v_head_ = new_head;
        }
        removed_count_out = removed;
        return true;
    }

    // Stage 4 ONLY: mirrors `llama_memory_seq_rm(mem, seq_id, p0, -1)` strictly AFTER
    // the 48-GDN recurrent state has already been restored to `p0 - 1` via
    // `llama_state_seq_set_data_ext(..., LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY)`.
    // Frees all cells belonging to `seq_id` with `pos >= p0` and updates `v_head_ = min(v_head_, first_freed)`.
    bool apply_seq_rm_tail_after_recurrent_restore(
        int32_t seq_id,
        int32_t p0,
        uint32_t & removed_count_out,
        std::string & err
    ) {
        removed_count_out = 0u;
        if (seq_id < 0) {
            err = "SEQ_RM_TAIL_FAIL: seq_id < 0 is forbidden";
            return false;
        }
        if (p0 < 0) {
            err = "SEQ_RM_TAIL_FAIL: p0 < 0 is forbidden";
            return false;
        }
        uint32_t new_head = kv_size_;
        uint32_t removed = 0u;
        for (uint32_t i = 0; i < kv_size_; i++) {
            auto & c = cells_[i];
            if (!c.occupied || c.seq_id != seq_id) {
                continue;
            }
            if (c.pos >= p0) {
                if (seq_id == 0) {
                    seq0_pos_to_slot_.erase(c.pos);
                }
                c.occupied = false;
                c.seq_id = -1;
                c.pos = -1;
                used_--;
                removed++;
                if (new_head == kv_size_) {
                    new_head = i;
                }
            }
        }
        if (new_head != kv_size_ && new_head < v_head_) {
            v_head_ = new_head;
        }
        removed_count_out = removed;
        return true;
    }

    // Return the largest logical position currently occupied on `seq_id == 0` (or `-1` if empty).
    int32_t max_seq0_pos() const noexcept {
        int32_t mx = -1;
        for (const auto & kv : seq0_pos_to_slot_) {
            if (kv.first > mx) {
                mx = kv.first;
            }
        }
        return mx;
    }

    // Collect minimal contiguous physical-slot runs for all `page_tokens` tokens of logical page `page_id`
    // in `seq_id = 0` (`pos = page_id * page_tokens + t`, `t in [0, page_tokens)`).
    // Fails closed if ANY token of the page is missing or falls inside the reserved fetch zone.
    bool collect_page_slot_runs(
        uint32_t page_id,
        uint32_t page_tokens,
        std::vector<SlotRun> & runs_out,
        std::string & err
    ) const {
        runs_out.clear();
        if (page_tokens == 0u) {
            err = "collect_page_slot_runs: page_tokens must be > 0";
            return false;
        }
        const uint64_t pos_base_u64 = static_cast<uint64_t>(page_id) * static_cast<uint64_t>(page_tokens);
        if (pos_base_u64 + static_cast<uint64_t>(page_tokens) >
            static_cast<uint64_t>((std::numeric_limits<int32_t>::max)())) {
            err = "collect_page_slot_runs: page position overflow for page_id=" + std::to_string(page_id);
            return false;
        }
        const int32_t pos_base = static_cast<int32_t>(pos_base_u64);

        for (uint32_t t = 0; t < page_tokens; t++) {
            uint32_t slot = 0u;
            if (!lookup_seq0_slot(pos_base + static_cast<int32_t>(t), slot)) {
                err = "collect_page_slot_runs: missing seq0 slot for page=" + std::to_string(page_id) +
                      " tok_off=" + std::to_string(t) + " pos=" + std::to_string(pos_base + static_cast<int32_t>(t));
                runs_out.clear();
                return false;
            }
            if (slot < reserved_fetch_slots_ || slot >= kv_size_) {
                err = "collect_page_slot_runs: invalid slot=" + std::to_string(slot) +
                      " for page=" + std::to_string(page_id);
                runs_out.clear();
                return false;
            }
            if (!runs_out.empty() &&
                runs_out.back().slot_start + runs_out.back().count == slot &&
                runs_out.back().page_tok_offset + runs_out.back().count == t) {
                runs_out.back().count++;
            } else {
                runs_out.push_back(SlotRun{slot, 1u, t});
            }
        }
        return true;
    }

    // Coalesce sorted distinct page IDs into contiguous half-open token ranges `[p0, p1)`.
    static bool coalesce_pages_to_pos_ranges(
        const std::vector<uint32_t> & page_ids,
        uint32_t page_tokens,
        std::vector<PosRange> & ranges_out,
        std::string & err
    ) {
        ranges_out.clear();
        if (page_tokens == 0u) {
            err = "coalesce_pages_to_pos_ranges: page_tokens must be > 0";
            return false;
        }
        if (page_ids.empty()) {
            return true;
        }
        std::vector<uint32_t> sorted = page_ids;
        std::sort(sorted.begin(), sorted.end());
        for (size_t i = 0; i < sorted.size(); i++) {
            if (i > 0 && sorted[i] == sorted[i - 1u]) {
                err = "coalesce_pages_to_pos_ranges: duplicate page_id=" + std::to_string(sorted[i]);
                ranges_out.clear();
                return false;
            }
            const uint64_t p0_u64 = static_cast<uint64_t>(sorted[i]) * static_cast<uint64_t>(page_tokens);
            const uint64_t p1_u64 = p0_u64 + static_cast<uint64_t>(page_tokens);
            if (p1_u64 > static_cast<uint64_t>((std::numeric_limits<int32_t>::max)())) {
                err = "coalesce_pages_to_pos_ranges: position overflow for page_id=" + std::to_string(sorted[i]);
                ranges_out.clear();
                return false;
            }
            const int32_t p0 = static_cast<int32_t>(p0_u64);
            const int32_t p1 = static_cast<int32_t>(p1_u64);
            if (!ranges_out.empty() && ranges_out.back().p1 == p0) {
                ranges_out.back().p1 = p1;
            } else {
                ranges_out.push_back(PosRange{p0, p1});
            }
        }
        return true;
    }

    // Stage 7: Export all occupied `seq_id = 0` cells in strictly ascending
    // physical slot index order (`0 .. kv_size - 1`), mirroring `llama_kv_cache::state_write`.
    bool export_seq0_cells_asc(std::vector<CompactedCellRecord> & out, std::string & err) const {
        out.clear();
        if (kv_size_ == 0u || cells_.size() != static_cast<size_t>(kv_size_)) {
            err = "KvSlotTracker::export_seq0_cells_asc: tracker not initialized";
            return false;
        }
        out.reserve(seq0_pos_to_slot_.size());
        for (uint32_t slot = 0u; slot < kv_size_; slot++) {
            const KvCellState & c = cells_[slot];
            if (!c.occupied) continue;
            if (c.seq_id != 0) {
                if (reserved_fetch_slots_ == 0u) {
                    err = "KvSlotTracker::export_seq0_cells_asc: unexpected non-seq0 cell at slot=" +
                          std::to_string(slot) + " seq_id=" + std::to_string(c.seq_id);
                    out.clear();
                    return false;
                }
                continue;
            }
            if (c.pos < 0) {
                err = "KvSlotTracker::export_seq0_cells_asc: negative pos at slot=" + std::to_string(slot);
                out.clear();
                return false;
            }
            out.push_back(CompactedCellRecord{slot, c.pos});
        }
        if (out.size() != seq0_pos_to_slot_.size()) {
            err = "KvSlotTracker::export_seq0_cells_asc: count mismatch (exported=" +
                  std::to_string(out.size()) + " vs seq0_map=" + std::to_string(seq0_pos_to_slot_.size()) + ")";
            out.clear();
            return false;
        }
        return true;
    }

    // Stage 7: Rebuild a gap-free compacted `seq_id = 0` tracker matching
    // `llama_kv_cache::state_read_meta` + `find_slot` (`dest_seq_id = 0`), placing cells at
    // `[0 .. compacted_positions.size())` in ascending original-slot order with `v_head_ = 0`,
    // and fail-closed verifying that every active pool slot `s in [0, verify_pool_pages)`
    // occupies physical cells `[s * page_tokens, (s + 1) * page_tokens)` with `pos == cell`.
    bool rebuild_compacted_seq0(
        uint32_t kv_size,
        const std::vector<int32_t> & compacted_positions,
        uint32_t verify_pool_pages,
        uint32_t page_tokens,
        std::string & err
    ) {
        if (kv_size == 0u) {
            err = "KvSlotTracker::rebuild_compacted_seq0: kv_size must be > 0";
            return false;
        }
        if (compacted_positions.size() > static_cast<size_t>(kv_size)) {
            err = "KvSlotTracker::rebuild_compacted_seq0: cell_count (" +
                  std::to_string(compacted_positions.size()) + ") exceeds kv_size (" +
                  std::to_string(kv_size) + ")";
            return false;
        }
        uint64_t verify_pool_cells = 0ull;
        if (verify_pool_pages > 0u) {
            if (page_tokens == 0u) {
                err = "KvSlotTracker::rebuild_compacted_seq0: page_tokens must be > 0";
                return false;
            }
            verify_pool_cells =
                static_cast<uint64_t>(verify_pool_pages) * static_cast<uint64_t>(page_tokens);
            if (verify_pool_cells > static_cast<uint64_t>(compacted_positions.size())) {
                err = "KvSlotTracker::rebuild_compacted_seq0: active pool cells (" +
                      std::to_string(verify_pool_cells) + ") exceed compacted cell_count (" +
                      std::to_string(compacted_positions.size()) + ")";
                return false;
            }
        }

        std::vector<KvCellState> new_cells(kv_size, KvCellState{});
        std::unordered_map<int32_t, uint32_t> new_map;
        new_map.reserve(compacted_positions.size());

        for (size_t i = 0u; i < compacted_positions.size(); i++) {
            const int32_t p = compacted_positions[i];
            if (p < 0) {
                err = "KvSlotTracker::rebuild_compacted_seq0: negative pos=" + std::to_string(p) +
                      " at compacted slot=" + std::to_string(i);
                return false;
            }
            const uint32_t slot = static_cast<uint32_t>(i);
            if (!new_map.emplace(p, slot).second) {
                err = "KvSlotTracker::rebuild_compacted_seq0: duplicate pos=" + std::to_string(p) +
                      " at compacted slot=" + std::to_string(i);
                return false;
            }
            new_cells[slot].occupied = true;
            new_cells[slot].seq_id = 0;
            new_cells[slot].pos = p;
        }

        // mandatory check: pool slot `s` MUST remain in `[s*page_tokens, (s+1)*page_tokens)`
        for (uint64_t c = 0ull; c < verify_pool_cells; c++) {
            const uint32_t cu = static_cast<uint32_t>(c);
            if (!new_cells[cu].occupied || new_cells[cu].seq_id != 0 ||
                new_cells[cu].pos != static_cast<int32_t>(cu)) {
                err = "POOL_SLOT_COMPACTION_DRIFT: pool slot=" +
                      std::to_string(cu / page_tokens) + " cell=" + std::to_string(cu) +
                      " expected pos=" + std::to_string(cu) + " got pos=" +
                      std::to_string(new_cells[cu].pos);
                return false;
            }
        }

        kv_size_ = kv_size;
        reserved_fetch_slots_ = 0u;
        v_head_ = 0u;
        used_ = static_cast<uint32_t>(compacted_positions.size());
        cells_ = std::move(new_cells);
        seq0_pos_to_slot_ = std::move(new_map);
        return true;
    }

private:
    uint32_t kv_size_ = 0u;
    uint32_t reserved_fetch_slots_ = 0u;
    uint32_t v_head_ = 0u;
    uint32_t used_ = 0u;
    std::vector<KvCellState> cells_;
    std::unordered_map<int32_t, uint32_t> seq0_pos_to_slot_;
};

// Pure synthetic unit tests for `KvSlotTracker` (invoked by `mini_engine --self-test`).
inline bool run_kv_slot_tracker_self_tests(std::string & err) {
    // Test 1: Fetch-slot reservation [0, 128) + scattered reuse after seq_rm + coalesced SlotRuns
    {
        KvSlotTracker tr;
        if (!tr.init(/*kv_size=*/512u, /*reserved_fetch_slots=*/128u, err)) {
            return false;
        }
        // Reserve 128 slots on seq_id = 1 in 2 batches of 64
        for (int32_t b = 0; b < 2; b++) {
            std::vector<int32_t> pos(64);
            for (int32_t i = 0; i < 64; i++) pos[static_cast<size_t>(i)] = b * 64 + i;
            std::vector<int64_t> pred;
            if (!tr.predict_find_slot(64u, pred, err)) return false;
            if (pred.front() != static_cast<int64_t>(b * 64) || pred.back() != static_cast<int64_t>(b * 64 + 63)) {
                err = "tracker selftest 1: fetch reservation did not land in [0,128)";
                return false;
            }
            if (!tr.verify_and_commit_batch(1, pos, pred, pred, err)) return false;
        }
        if (tr.v_head() != 128u || tr.used() != 128u || tr.seq0_count() != 0u) {
            err = "tracker selftest 1: post-reservation state mismatch";
            return false;
        }

        // Decode 5 pages (320 tokens) on seq_id = 0 -> occupies physical slots [128, 448)
        for (int32_t p = 0; p < 5; p++) {
            std::vector<int32_t> pos(64);
            for (int32_t i = 0; i < 64; i++) pos[static_cast<size_t>(i)] = p * 64 + i;
            std::vector<int64_t> pred;
            if (!tr.predict_find_slot(64u, pred, err)) return false;
            // Verify mask cross-check before commit: fetch slots [0,128) MUST be -inf for seq_id = 0!
            const size_t n_kv = 512u;
            std::vector<uint16_t> mask(64u * n_kv, kMaskFp16NegInf);
            for (size_t r = 0; r < 64u; r++) {
                const int32_t q_pos = pos[r];
                for (uint32_t j = 128u; j < 128u + static_cast<uint32_t>(p * 64); j++) {
                    mask[r * n_kv + j] = kMaskFp16PosZero;
                }
                for (size_t j = 0; j <= r; j++) {
                    mask[r * n_kv + static_cast<size_t>(pred[j])] = kMaskFp16PosZero;
                }
                (void)q_pos;
            }
            if (!tr.verify_against_kq_mask_pre_commit(mask.data(), n_kv, 0, pos, pred, err)) {
                return false;
            }
            // Tamper 1 fetch-zone cell to 0x0000 -> MUST fail closed!
            mask[0u * n_kv + 5u] = kMaskFp16PosZero;
            std::string tmp_err;
            if (tr.verify_against_kq_mask_pre_commit(mask.data(), n_kv, 0, pos, pred, tmp_err)) {
                err = "tracker selftest 1: mask cross-check missed leaked fetch-slot cell";
                return false;
            }
            if (!tr.verify_and_commit_batch(0, pos, pred, pred, err)) return false;
        }

        // Evict page 1 ([64, 128)) and page 3 ([192, 256)) -> frees [192, 256) and [320, 384)
        // Leaves page 0 at [128,192), page 2 at [256,320), page 4 at [384,448)
        uint32_t rm1 = 0u, rm2 = 0u;
        if (!tr.apply_seq_rm(0, 64, 128, 319, rm1, err) || rm1 != 64u) {
            err = "tracker selftest 1: seq_rm page 1 failed: " + err;
            return false;
        }
        if (!tr.apply_seq_rm(0, 192, 256, 319, rm2, err) || rm2 != 64u) {
            err = "tracker selftest 1: seq_rm page 3 failed: " + err;
            return false;
        }
        if (tr.v_head() != 192u || tr.used() != 320u) {
            err = "tracker selftest 1: v_head/used after seq_rm mismatch";
            return false;
        }

        // Next batch of 96 tokens (pos 320..415) MUST scatter across [192..255] (64) + [320..351] (32)!
        std::vector<int32_t> pos96(96);
        for (int32_t i = 0; i < 96; i++) pos96[static_cast<size_t>(i)] = 320 + i;
        std::vector<int64_t> pred96;
        if (!tr.predict_find_slot(96u, pred96, err)) return false;
        if (pred96[0] != 192 || pred96[63] != 255 || pred96[64] != 320 || pred96[95] != 351) {
            err = "tracker selftest 1: scattered prediction mismatch";
            return false;
        }
        // Intentional 1-slot discrepancy -> MUST fail closed!
        auto bad_actual = pred96;
        bad_actual[64] = 321;
        std::string tmp_err;
        if (tr.verify_and_commit_batch(0, pos96, pred96, bad_actual, tmp_err)) {
            err = "tracker selftest 1: accepted 1-slot mismatch";
            return false;
        }
        if (!tr.verify_and_commit_batch(0, pos96, pred96, pred96, err)) return false;

        // Next batch of 32 tokens (pos 416..447) completes page 6 ([384..447]) into [352..383]
        // Wait: page 5 is pos [320..383] -> slots [192..255] (1 run)
        // Page 6 is pos [384..447]: pos 384..415 at [320..351], pos 416..447 at [352..383] (1 run)
        // Let's also test a page split across TWO non-contiguous runs!
        // Remove 32 tokens of page 4 ([256..288) -> slots [384..416)), then insert 64 tokens (pos 416..479):
        //   First 32 land at [352..383], next 32 land at [384..415] (adjacent), wait ->
        //   Instead: remove page 2 ([128..192) -> slots [256..320)), keep v_head at 352:
        //   head_cur = 352 <= used (416) + 2*64 (128) = 544 -> stays at 352!
        //   Wait: seq_rm sets v_head = min(v_head, 256) = 256!
        //   Now free slots are [256..319] (64), [352..383] (32), [448..511] (64).
        //   Decode 32 tokens (pos 416..447) -> [256..287], v_head = 288.
        //   Now page 6 (pos 384..447) has pos 384..415 at [320..351] and pos 416..447 at [256..287] -> TWO runs!
        uint32_t rm3 = 0u;
        if (!tr.apply_seq_rm(0, 128, 192, 415, rm3, err) || rm3 != 64u) return false;
        std::vector<int32_t> pos32(32);
        for (int32_t i = 0; i < 32; i++) pos32[static_cast<size_t>(i)] = 416 + i;
        std::vector<int64_t> pred32;
        if (!tr.predict_find_slot(32u, pred32, err)) return false;
        if (pred32.front() != 256 || pred32.back() != 287) {
            err = "tracker selftest 1: reuse at 256..287 mismatch";
            return false;
        }
        if (!tr.verify_and_commit_batch(0, pos32, pred32, pred32, err)) return false;

        std::vector<SlotRun> runs6;
        if (!tr.collect_page_slot_runs(/*page_id=*/6u, 64u, runs6, err)) return false;
        if (runs6.size() != 2u ||
            runs6[0].slot_start != 320u || runs6[0].count != 32u || runs6[0].page_tok_offset != 0u ||
            runs6[1].slot_start != 256u || runs6[1].count != 32u || runs6[1].page_tok_offset != 32u) {
            err = "tracker selftest 1: 2-run split page collection mismatch";
            return false;
        }

        // Verify seq_id = 1 fetch slots [0, 128) were NEVER modified
        for (uint32_t i = 0; i < 128u; i++) {
            if (!tr.cells()[i].occupied || tr.cells()[i].seq_id != 1 || tr.cells()[i].pos != static_cast<int32_t>(i)) {
                err = "tracker selftest 1: seq_id=1 fetch slot corrupted at " + std::to_string(i);
                return false;
            }
        }
    }

    // Test 2: 48-GDN `seq_rm` safety guard rejections + wrap-around `head_cur > used + 2*n_tokens`
    {
        std::string tmp_err;
        if (KvSlotTracker::validate_seq_rm_bounds(-1, 64, 511, tmp_err)) {
            err = "tracker selftest 2: accepted p0 < 0";
            return false;
        }
        if (KvSlotTracker::validate_seq_rm_bounds(64, -1, 511, tmp_err)) {
            err = "tracker selftest 2: accepted p1 < 0";
            return false;
        }
        if (KvSlotTracker::validate_seq_rm_bounds(128, 128, 511, tmp_err)) {
            err = "tracker selftest 2: accepted p0 == p1";
            return false;
        }
        if (KvSlotTracker::validate_seq_rm_bounds(128, 512, 511, tmp_err)) {
            err = "tracker selftest 2: accepted p1 > last_decoded_pos (GDN tail breach!)";
            return false;
        }
        if (!KvSlotTracker::validate_seq_rm_bounds(128, 511, 511, tmp_err)) {
            err = "tracker selftest 2: rejected boundary p1 == last_decoded_pos";
            return false;
        }

        // Coalesce pages -> contiguous PosRanges + duplicate fail-closed
        std::vector<PosRange> ranges;
        if (!KvSlotTracker::coalesce_pages_to_pos_ranges({5u, 2u, 3u, 8u, 6u}, 64u, ranges, err)) {
            return false;
        }
        if (ranges.size() != 3u ||
            ranges[0].p0 != 128 || ranges[0].p1 != 256 ||
            ranges[1].p0 != 320 || ranges[1].p1 != 448 ||
            ranges[2].p0 != 512 || ranges[2].p1 != 576) {
            err = "tracker selftest 2: coalesce_pages_to_pos_ranges mismatch";
            return false;
        }
        if (KvSlotTracker::coalesce_pages_to_pos_ranges({2u, 2u}, 64u, ranges, tmp_err)) {
            err = "tracker selftest 2: accepted duplicate page in coalesce";
            return false;
        }
    }

    // Test 3 (Stage 7 `e7`): Compaction across `seq_rm` holes AND ring wrap-around,
    // verifying exact ascending-slot order preservation, `v_head == 0`, pool-slot `[s*64, s*64+64)`
    // residency check, post-restore `predict_find_slot`, and fail-closed drift rejection.
    {
        KvSlotTracker tr;
        // Pool F=2 (slots 0..127), recent ring in [128..383] (kv_size=384)
        if (!tr.init(/*kv_size=*/384u, /*reserved_fetch_slots=*/0u, err)) {
            return false;
        }
        // Decode 5 pages (0..4, pos 0..319) -> fills slots [0..319]
        for (int32_t p = 0; p < 5; p++) {
            std::vector<int32_t> pos(64);
            for (int32_t i = 0; i < 64; i++) pos[static_cast<size_t>(i)] = p * 64 + i;
            std::vector<int64_t> pred;
            if (!tr.predict_find_slot(64u, pred, err) ||
                !tr.verify_and_commit_batch(0, pos, pred, pred, err)) {
                return false;
            }
        }
        // Evict page 2 ([128..192) -> frees slots [128..191]), leaving hole between pool [0..127] and [192..319]
        uint32_t rm_n = 0u;
        if (!tr.apply_seq_rm(0, 128, 192, 319, rm_n, err) || rm_n != 64u) {
            return false;
        }
        // Decode page 5 (pos 320..383) -> wraps/reuses hole at slots [128..191]!
        // Now physical layout has out-of-pos order:
        //   slots [0..127]   = pos [0..127]   (pool pages 0, 1)
        //   slots [128..191] = pos [320..383] (page 5, wrapped!)
        //   slots [192..255] = pos [192..255] (page 3)
        //   slots [256..319] = pos [256..319] (page 4)
        // Now evict page 3 ([192..256) -> frees slots [192..255]) leaving a real gap!
        {
            std::vector<int32_t> pos(64);
            for (int32_t i = 0; i < 64; i++) pos[static_cast<size_t>(i)] = 320 + i;
            std::vector<int64_t> pred;
            if (!tr.predict_find_slot(64u, pred, err) || pred.front() != 128 || pred.back() != 191 ||
                !tr.verify_and_commit_batch(0, pos, pred, pred, err)) {
                err = "tracker selftest 3: wrap reuse into [128..191] failed";
                return false;
            }
        }
        if (!tr.apply_seq_rm(0, 192, 256, 383, rm_n, err) || rm_n != 64u) {
            return false;
        }
        // Decode 32 tokens (pos 384..415) -> lands at [192..223], leaving hole at [224..255],
        // followed by page 4 at [256..319], then free [320..383].
        {
            std::vector<int32_t> pos(32);
            for (int32_t i = 0; i < 32; i++) pos[static_cast<size_t>(i)] = 384 + i;
            std::vector<int64_t> pred;
            if (!tr.predict_find_slot(32u, pred, err) || pred.front() != 192 || pred.back() != 223 ||
                !tr.verify_and_commit_batch(0, pos, pred, pred, err)) {
                err = "tracker selftest 3: partial hole fill failed";
                return false;
            }
        }

        std::vector<CompactedCellRecord> exported;
        if (!tr.export_seq0_cells_asc(exported, err)) {
            return false;
        }
        // Expect 128 (pool) + 64 (page 5) + 32 (page 6a) + 64 (page 4) = 288 occupied cells
        if (exported.size() != 288u) {
            err = "tracker selftest 3: exported count mismatch (" + std::to_string(exported.size()) + ")";
            return false;
        }
        std::vector<int32_t> comp_pos;
        comp_pos.reserve(exported.size());
        for (size_t i = 0u; i < exported.size(); i++) {
            if (i > 0u && exported[i].orig_slot <= exported[i - 1u].orig_slot) {
                err = "tracker selftest 3: exported slots not strictly ascending";
                return false;
            }
            comp_pos.push_back(exported[i].pos);
        }
        // Verify exact wrapped physical order (NOT pos-sorted!):
        // [0..127]->pos 0..127, [128..191]->pos 320..383, [192..223]->pos 384..415, [224..287]->pos 256..319
        if (comp_pos[128] != 320 || comp_pos[191] != 383 ||
            comp_pos[192] != 384 || comp_pos[223] != 415 ||
            comp_pos[224] != 256 || comp_pos[287] != 319) {
            err = "tracker selftest 3: wrapped physical order mismatch";
            return false;
        }

        KvSlotTracker rebuilt;
        if (!rebuilt.rebuild_compacted_seq0(384u, comp_pos, /*verify_pool_pages=*/2u, 64u, err)) {
            return false;
        }
        if (rebuilt.v_head() != 0u || rebuilt.used() != 288u || rebuilt.seq0_count() != 288u ||
            rebuilt.max_seq0_pos() != 415) {
            err = "tracker selftest 3: rebuilt metadata mismatch";
            return false;
        }
        // Verify all slots [0..287] are occupied gap-free and [288..383] are empty
        for (uint32_t c = 0u; c < 384u; c++) {
            const bool exp_occ = (c < 288u);
            if (rebuilt.cells()[c].occupied != exp_occ) {
                err = "tracker selftest 3: rebuilt occupancy mismatch at slot=" + std::to_string(c);
                return false;
            }
            if (exp_occ && rebuilt.cells()[c].pos != comp_pos[c]) {
                err = "tracker selftest 3: rebuilt pos mismatch at slot=" + std::to_string(c);
                return false;
            }
        }
        // Next predict_find_slot(16) MUST land contiguously at [288..303]
        std::vector<int64_t> next_pred;
        if (!rebuilt.predict_find_slot(16u, next_pred, err) ||
            next_pred.front() != 288 || next_pred.back() != 303) {
            err = "tracker selftest 3: post-compaction predict_find_slot mismatch";
            return false;
        }

        // Fail-closed: pool slot drift (swap cell 64's pos) MUST be rejected!
        auto bad_pool = comp_pos;
        bad_pool[64] = 9999;
        std::string perr;
        KvSlotTracker bad_tr;
        if (bad_tr.rebuild_compacted_seq0(384u, bad_pool, /*verify_pool_pages=*/2u, 64u, perr)) {
            err = "tracker selftest 3: accepted drifted pool slot pos";
            return false;
        }
        // Fail-closed: duplicate pos MUST be rejected!
        auto dup_pos = comp_pos;
        dup_pos[200] = dup_pos[199];
        if (bad_tr.rebuild_compacted_seq0(384u, dup_pos, /*verify_pool_pages=*/2u, 64u, perr)) {
            err = "tracker selftest 3: accepted duplicate pos";
            return false;
        }
        // Fail-closed: cell_count > kv_size MUST be rejected!
        if (bad_tr.rebuild_compacted_seq0(200u, comp_pos, /*verify_pool_pages=*/2u, 64u, perr)) {
            err = "tracker selftest 3: accepted cell_count > kv_size";
            return false;
        }
    }

    return true;
}

}  // namespace x15_mini
