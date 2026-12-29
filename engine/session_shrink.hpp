// session_shrink.hpp: reopen a saved session with a SMALLER pool.
//
// While answering, the cost of one computation grows with the number of cells in use. After reading, most of the pool holds
// "leftovers" (the newest pages before the recent window) that no question asked for. `--session-shrink-pool 1` drops them when
// the session is opened, so that the questions run with fewer cells. Nothing is read again and nothing on disk is changed.
//
// The remaining cells fit into a smaller context, so `--ctx` may also be smaller than the saved one.
//
// It rewrites the two buffers read from disk (`cells.bin`, `state.bin`) before `restore_session_into_ctx`:
//   - pinned pages stay; the rest of the new pool is filled with the newest pages; every other page leaves VRAM only
//     (each pool page is also in the shelf, so a later question can still fetch it)
//   - new slot order = pinned pages (ascending), then the others (ascending): the oldest leftover is evicted first
//   - pool cells keep `pos == cell`; the recent window moves down to `[F' * 64, ...)`; the recurrent part is copied as it is
// Every irregularity is an error; there is no fallback to the full pool.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#include "pool_planner.hpp"
#include "session_store.hpp"

namespace x15_session {

struct ShrinkReport {
    uint32_t pool_from = 0u;
    uint32_t pool_to = 0u;
    uint32_t pinned = 0u;
    uint32_t kept_newest = 0u;
    uint32_t dropped = 0u;
    uint32_t window_cells = 0u;
    uint32_t ctx_from = 0u;  // filled in by the caller; the buffers below do not depend on the context size
    uint32_t ctx_to = 0u;
};

inline bool shrink_session_pool(
    const std::vector<uint8_t> & cells_in,
    const std::vector<uint8_t> & state_in,
    uint32_t new_pool,
    uint32_t page_tokens,
    int32_t kv_type_k,
    int32_t kv_type_v,
    uint32_t k_row_bytes,
    uint32_t v_row_bytes,
    std::vector<uint8_t> & cells_out,
    std::vector<uint8_t> & state_out,
    ShrinkReport & rep,
    std::string & err
) {
    cells_out.clear();
    state_out.clear();
    rep = ShrinkReport{};
    const auto fail = [&](const std::string & why) {
        err = "SESSION_SHRINK_FAIL: " + why;
        return false;
    };

    SessionStatePayload st;
    if (!deserialize_session_state(state_in.data(), state_in.size(), st, err)) return fail(err);
    const uint32_t F = st.pool_pages;
    const uint32_t nl = st.n_layers;
    const size_t pt = static_cast<size_t>(page_tokens);
    if (page_tokens == 0u || new_pool == 0u || new_pool >= F) {
        return fail("new pool " + std::to_string(new_pool) + " must be in [1, " + std::to_string(F) + ")");
    }
    if (st.active_pool_slots != F) {
        return fail("only " + std::to_string(st.active_pool_slots) + " of " + std::to_string(F) + " slots are in use");
    }

    // Cells: the pool is `pos == cell`; everything after it is the recent window, complete and in the far part's future
    const size_t pool_cells = static_cast<size_t>(F) * pt;
    const size_t n_cells = st.cell_positions.size();
    const uint64_t far_tokens = static_cast<uint64_t>(st.cur_far) * page_tokens;
    if (n_cells < pool_cells || st.prefix_tokens < far_tokens ||
        static_cast<uint64_t>(n_cells - pool_cells) != st.prefix_tokens - far_tokens) {
        return fail("cells=" + std::to_string(n_cells) + " do not equal the pool plus the recent window");
    }
    for (size_t c = 0u; c < n_cells; ++c) {
        const int64_t p = st.cell_positions[c];
        if (c < pool_cells ? p != static_cast<int64_t>(c)
                           : (p < static_cast<int64_t>(far_tokens) || p >= static_cast<int64_t>(st.prefix_tokens))) {
            return fail("cell " + std::to_string(c) + " has the unexpected position " + std::to_string(p));
        }
    }

    // Pages: the same in every layer, graduated, and pinned or not
    pool::PoolPlanner planner;
    size_t used = 0u;
    if (!planner.deserialize(st.planner_blob.data(), st.planner_blob.size(), used, err) || used != st.planner_blob.size()) {
        return fail("planner: " + err);
    }
    struct Kept { int32_t page; uint32_t slot; };
    std::vector<Kept> pinned, others;
    for (uint32_t s = 0u; s < F; ++s) {
        const int32_t page = st.residency[s];
        if (page < 0 || static_cast<uint32_t>(page) >= st.cur_far || st.is_graduated[static_cast<size_t>(page)] == 0u) {
            return fail("slot " + std::to_string(s) + " holds page " + std::to_string(page) + ", which is not in the shelf");
        }
        const bool pin = planner.is_slot_pinned(0, static_cast<int>(s));
        for (uint32_t L = 0u; L < nl; ++L) {
            const int li = static_cast<int>(L), si = static_cast<int>(s);
            if (st.residency[static_cast<size_t>(L) * F + s] != page || planner.page_at(li, si) != page ||
                planner.is_slot_pinned(li, si) != pin || !planner.is_slot_graduated(li, si)) {
                return fail("slot " + std::to_string(s) + " differs between layers");
            }
        }
        (pin ? pinned : others).push_back(Kept{page, s});
    }
    if (pinned.size() > static_cast<size_t>(new_pool)) {
        return fail(std::to_string(pinned.size()) + " pinned pages do not fit into " + std::to_string(new_pool));
    }
    const auto by_page = [](const Kept & a, const Kept & b) { return a.page < b.page; };
    std::sort(pinned.begin(), pinned.end(), by_page);
    std::sort(others.begin(), others.end(), by_page);
    const size_t n_newest = static_cast<size_t>(new_pool) - pinned.size();
    if (others.size() < n_newest) return fail("not enough pages for the new pool");
    std::vector<Kept> keep = pinned;
    keep.insert(keep.end(), others.end() - static_cast<std::ptrdiff_t>(n_newest), others.end());

    // cells.bin: head | n_stream, cell_count | one entry per cell | 16 B | K layers (12 B + rows) | V layers | recurrent
    CellsBinKvLayout lay;
    if (!parse_cells_bin_kv_layout(
            cells_in.data(), cells_in.size(), st.cell_positions, nl, kv_type_k, kv_type_v, k_row_bytes, v_row_bytes, lay, err)) {
        return fail(err);
    }
    const size_t new_pool_cells = static_cast<size_t>(new_pool) * pt;
    const size_t win_cells = n_cells - pool_cells;
    const size_t m = new_pool_cells + win_cells;
    const size_t stride = 12u + static_cast<size_t>(lay.cell_ext_bytes);
    constexpr size_t kEntries = 16u;  // io_magic, seq_id, n_stream, cell_count
    const auto put = [&](const uint8_t * p, size_t n) { cells_out.insert(cells_out.end(), p, p + n); };
    cells_out.reserve(kEntries + m * stride + 16u +
                      static_cast<size_t>(nl) * (24u + m * (static_cast<size_t>(k_row_bytes) + v_row_bytes)) + lay.recurrent_bytes);
    put(cells_in.data(), kEntries);
    const uint32_t m32 = static_cast<uint32_t>(m);
    std::memcpy(cells_out.data() + 12u, &m32, 4u);
    put(cells_in.data() + kEntries, new_pool_cells * stride);                            // positions 0 .. F'*64-1
    put(cells_in.data() + kEntries + pool_cells * stride, win_cells * stride);           // the recent window
    put(cells_in.data() + kEntries + n_cells * stride, 16u);
    const auto put_layer = [&](size_t data_off, size_t row) {
        put(cells_in.data() + data_off - 12u, 12u);
        for (const Kept & k : keep) put(cells_in.data() + data_off + static_cast<size_t>(k.slot) * pt * row, pt * row);
        put(cells_in.data() + data_off + pool_cells * row, win_cells * row);
    };
    for (uint32_t L = 0u; L < nl; ++L) put_layer(lay.k_layer_data_offsets[L], k_row_bytes);
    for (uint32_t L = 0u; L < nl; ++L) put_layer(lay.v_layer_data_offsets[L], v_row_bytes);
    put(cells_in.data() + lay.recurrent_offset, lay.recurrent_bytes);

    // state.bin: residency, planner and cell list of the new pool; page flags, counters and logits stay as they are
    pool::Config cfg;
    cfg.n_layers = static_cast<int>(nl);
    cfg.slots = static_cast<int>(new_pool);
    cfg.max_pages = static_cast<int>(st.max_pages);
    pool::PoolPlanner np;
    if (!np.init(cfg, err)) return fail("planner: " + err);
    std::vector<int32_t> residency(static_cast<size_t>(nl) * new_pool);
    for (size_t s = 0u; s < keep.size(); ++s) {
        if (!np.set_initial(static_cast<int>(s), keep[s].page, err) || !np.graduate(keep[s].page, s < pinned.size(), err)) {
            return fail("planner: " + err);
        }
        for (uint32_t L = 0u; L < nl; ++L) residency[static_cast<size_t>(L) * new_pool + s] = keep[s].page;
    }
    if (!np.serialize(st.planner_blob, err)) return fail("planner: " + err);
    st.residency = std::move(residency);
    st.pool_pages = new_pool;
    st.active_pool_slots = new_pool;
    st.cell_positions.erase(
        st.cell_positions.begin() + static_cast<std::ptrdiff_t>(new_pool_cells),
        st.cell_positions.begin() + static_cast<std::ptrdiff_t>(pool_cells));
    st.cell_orig_slots.resize(m);
    for (size_t i = 0u; i < m; ++i) st.cell_orig_slots[i] = static_cast<uint32_t>(i);
    if (!serialize_session_state(st, state_out, err)) return fail(err);

    // The new buffer must read back as a complete cells.bin with exactly the same recurrent part
    CellsBinKvLayout chk;
    if (!parse_cells_bin_kv_layout(
            cells_out.data(), cells_out.size(), st.cell_positions, nl, kv_type_k, kv_type_v, k_row_bytes, v_row_bytes, chk, err)) {
        return fail("the new cells do not read back: " + err);
    }
    if (chk.cell_ext_bytes != lay.cell_ext_bytes || chk.recurrent_bytes != lay.recurrent_bytes ||
        std::memcmp(cells_out.data() + chk.recurrent_offset, cells_in.data() + lay.recurrent_offset, lay.recurrent_bytes) != 0) {
        return fail("the recurrent part moved");
    }
    rep.pool_from = F;
    rep.pool_to = new_pool;
    rep.pinned = static_cast<uint32_t>(pinned.size());
    rep.kept_newest = static_cast<uint32_t>(n_newest);
    rep.dropped = F - new_pool;
    rep.window_cells = static_cast<uint32_t>(win_cells);
    return true;
}

// Synthetic session: 2 layers, pool 6, page = 4 words, 9 far pages, a recent window of 8 words; row bytes 3 (K) and 5 (V)
inline bool run_session_shrink_self_tests(std::string & err) {
    static constexpr uint32_t nl = 2u, F = 6u, pt = 4u, n_far = 9u, win = 8u, kb = 3u, vb = 5u, vocab = 4u;
    const std::vector<int32_t> pages = {0, 7, 2, 8, 6, 5};  // page in each slot; pages 0 and 2 are pinned
    const auto build = [&](std::vector<uint8_t> & cells, std::vector<uint8_t> & state,
                           const std::function<void(SessionStatePayload &)> & edit, int pinned_n) -> bool {
        SessionStatePayload st;
        st.n_layers = nl; st.pool_pages = F; st.max_pages = 16u; st.active_pool_slots = F; st.cur_far = n_far; st.vocab_size = vocab;
        st.prefix_tokens = n_far * pt + win; st.step_id = 77ull; st.graduated_pages_count = n_far; st.pinned_pages_count = 2ull;
        st.layer_loads_total.assign(nl, 3ull);
        st.is_graduated.assign(16u, 0u); st.is_pinned.assign(16u, 0u); st.is_user_excluded.assign(16u, 0u); st.attn_exclude_mask.assign(16u, 0u);
        for (uint32_t p = 0u; p < n_far; ++p) st.is_graduated[p] = 1u;
        st.is_pinned[0] = st.is_pinned[2] = 1u;
        pool::PoolPlanner pl;
        pool::Config c; c.n_layers = nl; c.slots = F; c.max_pages = 16;
        if (!pl.init(c, err)) return false;
        for (uint32_t s = 0u; s < F; ++s) {
            const bool pin = (pages[s] == 0 || pages[s] == 2 || static_cast<int>(s) < pinned_n);
            if (!pl.set_initial(static_cast<int>(s), pages[s], err) || !pl.graduate(pages[s], pin, err)) return false;
        }
        for (uint32_t L = 0u; L < nl; ++L) st.residency.insert(st.residency.end(), pages.begin(), pages.end());
        for (uint32_t i = 0u; i < F * pt + win; ++i) {
            st.cell_orig_slots.push_back(i < F * pt ? i : i + 3u);
            st.cell_positions.push_back(static_cast<int32_t>(i < F * pt ? i : n_far * pt + (i - F * pt)));
        }
        st.prefill_last_logits = {0.5f, 1.0f, -1.0f, 2.0f};
        if (!pl.serialize(st.planner_blob, err)) return false;
        edit(st);
        cells.clear();
        const auto u32 = [&](uint32_t v) { const uint8_t * b = reinterpret_cast<const uint8_t *>(&v); cells.insert(cells.end(), b, b + 4u); };
        const auto u64 = [&](uint64_t v) { const uint8_t * b = reinterpret_cast<const uint8_t *>(&v); cells.insert(cells.end(), b, b + 8u); };
        const uint32_t n = static_cast<uint32_t>(st.cell_positions.size());
        u32(kRecurrentMagic); u32(0u); u32(1u); u32(n);
        for (uint32_t i = 0u; i < n; ++i) { u32(static_cast<uint32_t>(st.cell_positions[i])); u32(1u); u32(0u); }
        u32(0u); u32(nl); u32(0u); u32(0u);
        // each row carries (layer, page or window word, word in page); K and V differ
        for (uint32_t kv = 0u; kv < 2u; ++kv) {
            const uint32_t row = kv == 0u ? kb : vb;
            for (uint32_t L = 0u; L < nl; ++L) {
                u32(7u + kv); u64(row);
                for (uint32_t i = 0u; i < n; ++i) {
                    const uint32_t tag = i < F * pt ? static_cast<uint32_t>(pages[i / pt]) * pt + i % pt : 100u + (i - F * pt);
                    std::vector<uint8_t> r(row, static_cast<uint8_t>(50u * kv + L));
                    r[0] = static_cast<uint8_t>(tag);
                    cells.insert(cells.end(), r.begin(), r.end());
                }
            }
        }
        u32(1u); u32(n_far * pt + win - 1u); u32(0u); u32(0u); u32(4u);
        for (uint32_t i = 0u; i < 11u; ++i) cells.push_back(static_cast<uint8_t>(200u + i));
        return serialize_session_state(st, state, err);
    };
    const auto keep_as_is = [](SessionStatePayload &) {};
    std::vector<uint8_t> cells, state, c2, s2;
    ShrinkReport rep;
    const auto shrink = [&](uint32_t to, std::string & e) { return shrink_session_pool(cells, state, to, pt, 7, 8, kb, vb, c2, s2, rep, e); };

    if (!build(cells, state, keep_as_is, 0)) { err = "session_shrink self-test build: " + err; return false; }
    if (!shrink(4u, err)) { err = "session_shrink self-test: " + err; return false; }
    const std::vector<int32_t> want = {0, 2, 7, 8};  // pinned, then the two newest of {5, 6, 7, 8}
    SessionStatePayload got;
    CellsBinKvLayout lay;
    if (!deserialize_session_state(s2.data(), s2.size(), got, err) ||
        !parse_cells_bin_kv_layout(c2.data(), c2.size(), got.cell_positions, nl, 7, 8, kb, vb, lay, err)) {
        err = "session_shrink self-test read back: " + err;
        return false;
    }
    bool ok = got.pool_pages == 4u && got.active_pool_slots == 4u && got.cell_positions.size() == 4u * pt + win && got.step_id == 77ull &&
              got.cur_far == n_far && rep.pinned == 2u && rep.kept_newest == 2u && rep.dropped == 2u && rep.window_cells == win;
    for (uint32_t L = 0u; L < nl && ok; ++L) {
        for (uint32_t i = 0u; i < 4u * pt + win && ok; ++i) {
            const bool in_pool = i < 4u * pt;
            const uint32_t tag = in_pool ? static_cast<uint32_t>(want[i / pt]) * pt + i % pt : 100u + (i - 4u * pt);
            ok = lay.k_row_ptr(c2.data(), L, i)[0] == tag && lay.v_row_ptr(c2.data(), L, i)[0] == tag &&
                 lay.k_row_ptr(c2.data(), L, i)[1] == L && lay.v_row_ptr(c2.data(), L, i)[1] == 50u + L &&
                 got.cell_positions[i] == static_cast<int32_t>(in_pool ? i : n_far * pt + (i - 4u * pt)) &&
                 (!in_pool || got.residency[static_cast<size_t>(L) * 4u + i / pt] == want[i / pt]);
        }
    }
    pool::PoolPlanner pl;
    size_t used = 0u;
    ok = ok && pl.deserialize(got.planner_blob.data(), got.planner_blob.size(), used, err) && used == got.planner_blob.size() &&
         pl.is_slot_pinned(1, 0) && pl.is_slot_pinned(1, 1) && !pl.is_slot_pinned(1, 2) && pl.page_at(1, 2) == 7;
    // the oldest leftover (page 7) makes room first, and the pinned pages never do
    std::vector<pool::Load> loads;
    const int ask[2] = {3, 4};
    ok = ok && pl.begin_step(78ull, err) && pl.insert_all(ask, 1, true, loads, err) && loads.size() == nl && loads[0].evicted_page == 7 &&
         pl.insert_all(ask + 1, 1, true, loads, err) && loads.back().evicted_page == 8;
    if (!ok) { err = "session_shrink self-test: wrong pages, rows, positions or planner after shrinking " + err; return false; }

    // Each irregularity must be refused with its own reason
    const auto refused = [&](const char * name, const char * word, uint32_t to, const std::function<void(SessionStatePayload &)> & edit, int pinned_n) -> bool {
        std::string e;
        if (!build(cells, state, edit, pinned_n)) { err = std::string("session_shrink self-test build ") + name + ": " + err; return false; }
        if (shrink(to, e) || e.find(word) == std::string::npos || !c2.empty() && !s2.empty()) {
            err = std::string("session_shrink self-test: not refused as expected: ") + name + " (" + e + ")";
            return false;
        }
        return true;
    };
    return refused("same size", "must be in", F, keep_as_is, 0) && refused("larger", "must be in", F + 1u, keep_as_is, 0) &&
           refused("zero", "must be in", 0u, keep_as_is, 0) && refused("too many pinned", "do not fit", 1u, keep_as_is, 0) &&
           refused("pool not full", "slots are in use", 4u, [](SessionStatePayload & s) { s.active_pool_slots = 5u; }, 0) &&
           refused("layers differ", "differs between layers", 4u, [](SessionStatePayload & s) { std::swap(s.residency[F + 3u], s.residency[F + 4u]); }, 0) &&
           refused("page not in the shelf", "not in the shelf", 4u, [](SessionStatePayload & s) { s.is_graduated[8] = 0u; }, 0) &&
           refused("window incomplete", "do not equal", 4u, [](SessionStatePayload & s) { s.cell_positions.pop_back(); s.cell_orig_slots.pop_back(); }, 0) &&
           refused("strange position", "unexpected position", 4u, [](SessionStatePayload & s) { s.cell_positions.back() = 1; }, 0);
}

}  // namespace x15_session
