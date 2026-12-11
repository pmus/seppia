#include "nn/moe.h"

#include "core/host/math.h"
#include "core/host/os.h"
#include "kernels/dense/dense.h"
#include "nn/nn_internal.h"

#include <algorithm>
#include <cstdio>
#include <stdexcept>

namespace seppia::nn {
namespace {

constexpr int k_prefill_stage_slots = 32;

// --- phase timing (opt-in: SEPPIA_PHASE_TIMING=1) ---------------------------
// Splits one MoE stage into "expert transfer" (cache::stage_batch, which pulls
// expert weights from pinned host RAM over PCIe) and "compute" (the wgemm that
// consumes them). One line per (layer, up/down). Events are read back with a
// synchronising event query, which costs ~10 us per sync; with ~800 stages per
// 128K prefill that is ~8 ms against a ~50 s total, i.e. under 0.02%.
struct PhaseTimer {
    bool on = false;
    cudaEvent_t e0 = nullptr;
    cudaEvent_t e1 = nullptr;
    cudaEvent_t e2 = nullptr;
    int seq = 0;
    double c_first = 0.0;
    double c_fill = 0.0;   // main-stream wait for the copy
    double c_copy = 0.0;   // the copy's own duration, measured on the copy stream
    double c_comp = 0.0;
    int c_batches = 0;
    double t_first = 0.0;
    double t_fill = 0.0;
    double t_copy = 0.0;
    double t_comp = 0.0;

    PhaseTimer() {
        on = env::integer_or("SEPPIA_PHASE_TIMING", 0) != 0;
        if (!on) return;
        if (cudaEventCreate(&e0) != cudaSuccess || cudaEventCreate(&e1) != cudaSuccess ||
            cudaEventCreate(&e2) != cudaSuccess) {
            on = false;
        }
    }

    void reset_call() noexcept {
        c_first = 0.0;
        c_fill = 0.0;
        c_copy = 0.0;
        c_comp = 0.0;
        c_batches = 0;
    }

    static double elapsed(cudaEvent_t a, cudaEvent_t b, Stream s) {
        if (cudaEventRecord(b, s) != cudaSuccess) return 0.0;
        if (cudaEventSynchronize(b) != cudaSuccess) return 0.0;
        float ms = 0.0f;
        if (cudaEventElapsedTime(&ms, a, b) != cudaSuccess) return 0.0;
        return static_cast<double>(ms);
    }

    void report(bool is_up, int tokens, int slots) noexcept {
        t_first += c_first;
        t_fill += c_fill;
        t_copy += c_copy;
        t_comp += c_comp;
        std::fprintf(stderr,
                     "[phase] L%02d %s tok=%d slots=%d batches=%d "
                     "first=%.3fs fillwait=%.3fs copy=%.3fs comp=%.3fs | "
                     "cum first=%.2fs fillwait=%.2fs copy=%.2fs comp=%.2fs\n",
                     seq / 2, is_up ? "up  " : "down", tokens, slots, c_batches,
                     c_first / 1000.0, c_fill / 1000.0, c_copy / 1000.0, c_comp / 1000.0,
                     t_first / 1000.0, t_fill / 1000.0, t_copy / 1000.0, t_comp / 1000.0);
        ++seq;
        reset_call();
    }
};

PhaseTimer& phase_timer() noexcept {
    static PhaseTimer t;
    return t;
}

// --- double buffering of the expert staging (opt-in: SEPPIA_MOE_DBLBUF=1) ----
// Without it a stage is strictly serial: stage_batch(b) copies batch b's experts
// from pinned host RAM into scratch, then launch_fn runs the GEMM on them, then
// the next batch repeats. With it, the copy of batch b+1 runs on a second stream
// while the GEMM of batch b runs on the main stream, so the two overlap.
//
// The buffers must be doubled, not just the streams: batch b and b+1 write
// different scratch (stage planes) and different tile lists (batch_work), and
// the GEMM of b is still reading them while b+1 is being filled.
//
// Honest caveat, measured before writing this: stage_fill_kernel does the copy
// with SM threads reading pinned host memory, and wgemm is also SM work, so the
// two compete for the same SMs. The ceiling on the win is therefore min(fill,
// comp) per batch, not fill + comp.
struct DblBufState {
    cudaStream_t s2 = nullptr;
    cudaEvent_t fill_done[2] = {nullptr, nullptr};
    cudaEvent_t comp_done[2] = {nullptr, nullptr};
    cudaEvent_t copy_start[2] = {nullptr, nullptr};   // timing enabled
    cudaEvent_t copy_end[2] = {nullptr, nullptr};     // timing enabled
    cudaEvent_t work_ready = nullptr;   // main stream has published the tile lists
    bool ok = false;

    DblBufState() {
        if (cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking) != cudaSuccess) return;
        if (cudaEventCreateWithFlags(&work_ready, cudaEventDisableTiming) != cudaSuccess) return;
        for (int i = 0; i < 2; ++i) {
            if (cudaEventCreateWithFlags(&fill_done[i], cudaEventDisableTiming) != cudaSuccess) return;
            if (cudaEventCreateWithFlags(&comp_done[i], cudaEventDisableTiming) != cudaSuccess) return;
            // copy_* must report elapsed time, so no DisableTiming on these.
            if (cudaEventCreate(&copy_start[i]) != cudaSuccess) return;
            if (cudaEventCreate(&copy_end[i]) != cudaSuccess) return;
        }
        ok = true;
    }
};

DblBufState& dbl_state() noexcept {
    static DblBufState s;
    return s;
}

bool dbl_enabled() noexcept {
    static const bool on = env::integer_or("SEPPIA_MOE_DBLBUF", 0) != 0;
    return on;
}

struct StageBinding {
    weights::Expert experts{};
    kernels::moe::cache::StagePlanes planes{};
};

const kernels::moe::cache::Plane* find_plane(const kernels::moe::cache::Table& t,
                                             const void* dst_ptr) noexcept {
    if (dst_ptr == nullptr) return nullptr;
    for (int i = 0; i < t.plane_count; ++i) {
        if (t.planes[i].dst == dst_ptr) return &t.planes[i];
    }
    return nullptr;
}

StageBinding bind_stage(Ctx& c, const weights::Expert& cached, const kernels::moe::cache::Table& t,
                        bool is_gate_up, int stage_slots) {
    StageBinding out{cached, {}};
    auto stage_ptr = [&](const void*& ptr) {
        const kernels::moe::cache::Plane* pl = find_plane(t, ptr);
        if (pl == nullptr) return;
        const std::size_t bytes = static_cast<std::size_t>(stage_slots) * pl->stride_bytes;
        auto ws = c.alloc_ws(bytes);
        ptr = ws.data;
        out.planes.planes[out.planes.plane_count++] = kernels::moe::cache::Plane{
            pl->src, static_cast<std::byte*>(ws.data), pl->stride_bytes};
    };
    if (is_gate_up) {
        stage_ptr(out.experts.w13);
        stage_ptr(out.experts.w13_scale);
        const void* f13 = out.experts.w13_factor;
        stage_ptr(f13);
        out.experts.w13_factor = static_cast<const float*>(f13);
    } else {
        stage_ptr(out.experts.w2);
        stage_ptr(out.experts.w2_scale);
        const void* f2 = out.experts.w2_factor;
        stage_ptr(f2);
        out.experts.w2_factor = static_cast<const float*>(f2);
    }
    return out;
}

struct MissContext {
    const kernels::moe::cache::Table* cache = nullptr;
    const kernels::moe::RouteWork* miss_work = nullptr;
    const std::int32_t* miss_experts = nullptr;
    const std::int32_t* miss_exp_n = nullptr;
    int max_tiles = 0;
    int max_misses = 0;
    bool active = false;
};

template <class Fp8Fn, class Q8Fn, class Int8Fn, class Bf16Fn>
void run_prefill_stage(Ctx& c, const weights::Expert& experts, weights::ExpertFormat fmt,
                       weights::GateUpLayout layout, bool is_gate_up, const std::uint16_t* in_bf16,
                       int q_rows, int q_cols, int tokens, const kernels::moe::RouteWork& work,
                       const MissContext* miss, std::uint16_t* out_bf16, const gpu::Facts& facts,
                       const kernels::moe::Shape& shape, Fp8Fn fp8_fn, Q8Fn q8_fn, Int8Fn int8_fn,
                       Bf16Fn bf16_fn) {
    const bool use_fp8 = kernels::moe::wgemm_fp8_supported(fmt, layout, is_gate_up, facts, shape);
    const bool use_q8 =
        !use_fp8 && kernels::moe::wgemm_q8_supported(fmt, layout, is_gate_up, facts, shape);
    const bool use_int8 =
        !use_fp8 && !use_q8 && !facts.has_fp8 &&
        kernels::moe::wgemm_int8_supported(fmt, layout, is_gate_up, facts, shape);

    auto tmp = c.scope();
    const bool reserve_stage = (miss != nullptr && miss->cache != nullptr);
    const int stage_slots =
        reserve_stage
            ? (c.is_measuring() ? std::min(k_prefill_stage_slots, shape.experts)
                                : std::min(k_prefill_stage_slots, std::max(1, miss->max_misses)))
            : 0;
    StageBinding stage{};
    kernels::moe::RouteWork batch_work = work;
    std::int32_t* batch_count = nullptr;
    // second buffer set, only allocated when double buffering is on
    StageBinding stage_b{};
    kernels::moe::RouteWork batch_work_b = work;
    std::int32_t* batch_count_b = nullptr;
    const bool dbl = dbl_enabled() && reserve_stage && !c.is_measuring();
    if (reserve_stage) {
        stage = bind_stage(c, experts, *miss->cache, is_gate_up, stage_slots);
        const std::size_t tile_ws_bytes =
            static_cast<std::size_t>(miss->max_tiles) * sizeof(kernels::moe::TileDesc) +
            2 * sizeof(std::int32_t);
        auto bws = c.alloc_ws(tile_ws_bytes);
        if (!c.is_measuring()) {
            batch_work.tiles = static_cast<kernels::moe::TileDesc*>(bws.data);
            batch_work.tiles_n = reinterpret_cast<std::int32_t*>(batch_work.tiles + miss->max_tiles);
            batch_count = batch_work.tiles_n + 1;
        }
        if (dbl) {
            // A second stage costs another stage_slots * stride per plane; the
            // bump allocator throws if it does not fit, which is a clean failure
            // rather than silent corruption.
            stage_b = bind_stage(c, experts, *miss->cache, is_gate_up, stage_slots);
            auto bws_b = c.alloc_ws(tile_ws_bytes);
            batch_work_b.tiles = static_cast<kernels::moe::TileDesc*>(bws_b.data);
            batch_work_b.tiles_n =
                reinterpret_cast<std::int32_t*>(batch_work_b.tiles + miss->max_tiles);
            batch_count_b = batch_work_b.tiles_n + 1;
        }
    }

    auto dispatch = [&](auto&& launch_fn) {
        PhaseTimer& pt = phase_timer();
        if (pt.on) cudaEventRecord(pt.e0, c.stream);
        launch_fn(experts, work);
        if (pt.on) pt.c_first += PhaseTimer::elapsed(pt.e0, pt.e1, c.stream);
        if (miss == nullptr || !miss->active || miss->max_misses <= 0) return;
        const int batches = math::ceil_div(miss->max_misses, stage_slots);

        DblBufState& db = dbl_state();
        if (dbl && db.ok && batches > 1) {
            StageBinding* sbuf[2] = {&stage, &stage_b};
            kernels::moe::RouteWork* wbuf[2] = {&batch_work, &batch_work_b};
            std::int32_t* cbuf[2] = {batch_count, batch_count_b};

            auto fill = [&](int b) {
                const int k = b & 1;
                // The tile list and the miss index array are produced on the main
                // stream (route + first pass). The copy stream must not read them
                // before they are published, otherwise stage_select_kernel walks a
                // half-written list and the fill reads a garbage source address.
                cudaStreamWaitEvent(db.s2, db.work_ready, 0);
                cudaStreamWaitEvent(db.s2, db.comp_done[k], 0);
                if (pt.on) cudaEventRecord(db.copy_start[k], db.s2);
                kernels::moe::cache::stage_batch(
                    shape.experts, miss->miss_work->tiles, miss->miss_work->tiles_n,
                    miss->miss_experts, miss->miss_exp_n, b * stage_slots, stage_slots,
                    wbuf[k]->tiles, wbuf[k]->tiles_n, cbuf[k], sbuf[k]->planes, facts.sms, db.s2);
                if (pt.on) cudaEventRecord(db.copy_end[k], db.s2);
                cudaEventRecord(db.fill_done[k], db.s2);
            };

            // Publish the tile lists produced above on the main stream.
            cudaEventRecord(db.work_ready, c.stream);

            // Prologue: start batch 0 on the copy stream. comp_done is empty for
            // the first two batches, and waiting on a never-recorded event is a
            // no-op in CUDA, so no special case is needed for b < 2.
            fill(0);

            for (int b = 0; b < batches; ++b) {
                const int k = b & 1;
                if (b + 1 < batches) fill(b + 1);
                // Timing note: with overlap the copy stream is already running, so
                // "fill" here is the time the main stream waits for that copy, not
                // the copy's own duration. That is the number that matters for
                // TTFT, but it is not comparable with the serial path's fill.
                if (pt.on) cudaEventRecord(pt.e0, c.stream);
                cudaStreamWaitEvent(c.stream, db.fill_done[k], 0);
                if (pt.on) {
                    pt.c_fill += PhaseTimer::elapsed(pt.e0, pt.e1, c.stream);
                    // copy_end[k] is complete here (we just waited on an event
                    // recorded after it on the same stream), so reading the copy's
                    // own duration costs nothing and does not add a sync.
                    float copy_ms = 0.0f;
                    if (cudaEventElapsedTime(&copy_ms, db.copy_start[k], db.copy_end[k]) ==
                        cudaSuccess) {
                        pt.c_copy += static_cast<double>(copy_ms);
                    }
                }
                if (pt.on) cudaEventRecord(pt.e1, c.stream);
                launch_fn(sbuf[k]->experts, *wbuf[k]);
                cudaEventRecord(db.comp_done[k], c.stream);
                if (pt.on) {
                    pt.c_comp += PhaseTimer::elapsed(pt.e1, pt.e2, c.stream);
                    ++pt.c_batches;
                }
            }
            // Drain: the caller rewinds the bump allocator when this stage ends,
            // so the copy stream must have finished before the scratch is reused.
            cudaStreamWaitEvent(c.stream, db.fill_done[(batches - 1) & 1], 0);
            return;
        }

        for (int b = 0; b < batches; ++b) {
            if (pt.on) cudaEventRecord(pt.e0, c.stream);
            kernels::moe::cache::stage_batch(
                shape.experts, miss->miss_work->tiles, miss->miss_work->tiles_n, miss->miss_experts,
                miss->miss_exp_n, b * stage_slots, stage_slots, batch_work.tiles,
                batch_work.tiles_n, batch_count, stage.planes, facts.sms, c.stream);
            if (pt.on) {
                // c_fill is cumulative, so add the delta, not the running total.
                const double dt = PhaseTimer::elapsed(pt.e0, pt.e1, c.stream);
                pt.c_fill += dt;
                pt.c_copy += dt;   // serial: the wait is the copy
            }
            if (pt.on) cudaEventRecord(pt.e1, c.stream);
            launch_fn(stage.experts, batch_work);
            if (pt.on) {
                pt.c_comp += PhaseTimer::elapsed(pt.e1, pt.e2, c.stream);
                ++pt.c_batches;
            }
        }
    };

    if (use_fp8) {
        auto q_codes = c.alloc<std::uint8_t>(q_rows, q_cols);
        auto q_scales = c.alloc<float>(q_rows, 1);
        if (c.is_measuring()) return;
        kernels::moe::quantize_fp8(in_bf16, q_rows, q_cols, q_codes.data, q_scales.data, c.stream);
        dispatch([&](const weights::Expert& ex, const kernels::moe::RouteWork& rw) {
            fp8_fn(ex, q_codes.data, q_scales.data, tokens, rw, out_bf16, facts, c.stream);
        });
    } else if (use_q8) {
        auto q_codes = c.alloc<std::int8_t>(q_rows, q_cols);
        auto q_ds = c.alloc<float>(q_rows, (q_cols / 32) * 2);
        if (c.is_measuring()) return;
        kernels::moe::quantize_q8(in_bf16, q_rows, q_cols, q_codes.data, q_ds.data, c.stream);
        dispatch([&](const weights::Expert& ex, const kernels::moe::RouteWork& rw) {
            q8_fn(ex, q_codes.data, q_ds.data, tokens, rw, out_bf16, facts, c.stream);
        });
    } else if (use_int8) {
        auto q_codes = c.alloc<std::int8_t>(q_rows, q_cols);
        auto q_scales = c.alloc<float>(q_rows, 1);
        if (c.is_measuring()) return;
        kernels::moe::quantize_int8(in_bf16, q_rows, q_cols, q_codes.data, q_scales.data, c.stream);
        dispatch([&](const weights::Expert& ex, const kernels::moe::RouteWork& rw) {
            int8_fn(ex, q_codes.data, q_scales.data, tokens, rw, out_bf16, facts, c.stream);
        });
    } else {
        if (c.is_measuring()) return;
        dispatch([&](const weights::Expert& ex, const kernels::moe::RouteWork& rw) {
            bf16_fn(ex, in_bf16, tokens, rw, out_bf16, facts, c.stream);
        });
    }

    PhaseTimer& pt = phase_timer();
    if (pt.on && !c.is_measuring()) pt.report(is_gate_up, tokens, stage_slots);
}

}  // namespace

kernels::moe::WorkspaceBytes MoE::workspace_bytes(int max_m,
                                                  int max_prefill_tokens) const noexcept {
    return kernels::moe::workspace_bytes(detail::resolve_facts(facts), detail::resolve_paths(paths),
                                         max_m, max_prefill_tokens, shape);
}

void MoE::decode(Ctx& c, Tensor<const __nv_bfloat16> x, const std::int32_t* idx, const float* wts,
                 const float* conv_w, float* conv_state, float* out_f32, float* conv_hist_f32,
                 const std::uint8_t* tree_mask, const kernels::moe::Workspace& ws) const {
    if (x.rows <= 0) return;
    if (x.rows > kernels::dense::k_max_decode_m || x.cols != shape.hidden) {
        throw std::invalid_argument("MoE::decode: shape mismatch");
    }

    const gpu::Facts& f = detail::resolve_facts(facts);
    const gpu::Paths& p = detail::resolve_paths(paths);

    auto tmp = c.scope();
    auto act = c.alloc<__nv_bfloat16>(x.rows * shape.top_k, shape.inter);
    kernels::moe::Workspace mws = ws;
    const auto wb = kernels::moe::workspace_bytes(f, p, x.rows, 0, shape);
    if (!detail::bind_scratch(c, mws, wb)) return;

    const auto* x_u16 = reinterpret_cast<const std::uint16_t*>(x.data);
    auto* act_u16 = reinterpret_cast<std::uint16_t*>(act.data);
    kernels::moe::up(x_u16, x.rows, idx, experts, act_u16, f, p, c.stream, shape);
    if (tree_mask != nullptr) {
        kernels::moe::down_tree(act_u16, x.rows, idx, wts, experts, conv_w, conv_state, out_f32,
                                conv_hist_f32, tree_mask, mws, f, p, c.stream, shape);
    } else {
        kernels::moe::down(act_u16, x.rows, idx, wts, experts, conv_w, conv_state, out_f32,
                           conv_hist_f32, mws, f, p, c.stream, shape);
    }
}

void MoE::prefill(Ctx& c, Tensor<const __nv_bfloat16> x, const float* router_logits,
                  Tensor<__nv_bfloat16> out, const kernels::moe::Workspace& ws,
                  const kernels::moe::cache::Table* cache, bool softmax_topk) const {
    if (x.cols != shape.hidden || out.rows != x.rows || out.cols != shape.hidden) {
        throw std::invalid_argument("MoE::prefill: shape mismatch");
    }
    if (x.empty()) return;
    if (router_logits == nullptr && router_w == nullptr) {
        throw std::invalid_argument("MoE::prefill: requires router_logits or router_w");
    }

    const gpu::Facts& f = detail::resolve_facts(facts);
    const gpu::Paths& p = detail::resolve_paths(paths);
    const int tokens = x.rows;

    auto tmp = c.scope();
    auto idx = c.alloc<std::int32_t>(tokens, shape.top_k);
    auto wts = c.alloc<float>(tokens, shape.top_k);
    auto act = c.alloc<__nv_bfloat16>(tokens * shape.top_k, shape.inter);
    auto down_buf = c.alloc<__nv_bfloat16>(tokens * shape.top_k, shape.hidden);

    kernels::moe::Workspace route_ws = ws;
    if (route_ws.scratch == nullptr) {
        auto rw = c.alloc_ws(kernels::moe::route_scratch_bytes(tokens, shape));
        route_ws.scratch = rw.data;
        route_ws.scratch_bytes = rw.bytes;
    }

    const float* logits = router_logits;
    Tensor<float> logits_buf{};
    if (logits == nullptr) {
        logits_buf = c.alloc<float>(tokens, shape.experts);
        auto blas_scope = c.scope();
        auto blas_ws = c.alloc_ws(blas_workspace_bytes);
        if (!c.is_measuring()) {
            kernels::blas::bf16_gemm(x.data, shape.hidden, router_w, shape.hidden, logits_buf.data,
                                     shape.experts, true, tokens, shape.experts, shape.hidden,
                                     blas_ws.data, blas_ws.bytes, c.stream, p.prefill_gemm, f.sms);
        }
        logits = logits_buf.data;
    }

    kernels::moe::RouteWork work{};
    if (!c.is_measuring()) {
        work = kernels::moe::bind_route_work(route_ws, tokens, shape);
        kernels::moe::topk(logits, router_bias, tokens, idx.data, wts.data, work.counts, c.stream,
                           shape, softmax_topk);
        kernels::moe::route(idx.data, tokens, work, c.stream);
    }

    const auto* x_u16 = reinterpret_cast<const std::uint16_t*>(x.data);
    auto* act_u16 = reinterpret_cast<std::uint16_t*>(act.data);
    auto* down_u16 = reinterpret_cast<std::uint16_t*>(down_buf.data);

    const bool use_cache = (cache != nullptr && cache->active());
    const bool use_exl3_v2 = !use_cache && kernels::moe::exl3_prefill_v2_supported(experts, shape);
    if (use_exl3_v2) {
        auto xh_buf = c.alloc<std::uint16_t>(tokens, shape.hidden);
        if (!c.is_measuring()) {
            kernels::moe::exl3_prefill_rot_x(x_u16, tokens, experts.w13_scale, xh_buf.data,
                                             shape.hidden, c.stream);
            kernels::moe::exl3_wgemm_gate_up_v2(experts, xh_buf.data, tokens, work, act_u16,
                                                c.stream);
            kernels::moe::exl3_wgemm_down_v2(experts, act_u16, tokens, work, down_u16, c.stream);
        }
    } else {
        const bool reserve_split = (cache != nullptr && cache->is_backed());
        kernels::moe::RouteWork hit_work = work;
        kernels::moe::RouteWork miss_work = work;
        MissContext miss_ctx{};
        auto split_scope = c.scope();
        if (reserve_split) {
            const int max_tiles = kernels::moe::tiles_capacity(tokens, shape);
            const std::size_t one_bytes =
                math::align_up(static_cast<std::size_t>(max_tiles) *
                                       sizeof(kernels::moe::TileDesc) +
                                   sizeof(std::int32_t),
                               std::size_t{256});
            auto hit_ws = c.alloc_ws(one_bytes);
            auto miss_ws = c.alloc_ws(one_bytes);
            auto exp_ws = c.alloc_ws(static_cast<std::size_t>(shape.experts + 1) * sizeof(std::int32_t));
            miss_ctx.cache = cache;
            miss_ctx.miss_work = &miss_work;
            miss_ctx.max_tiles = max_tiles;
            miss_ctx.active = use_cache;
            const int unique_max = std::min(shape.experts, tokens * shape.top_k);
            miss_ctx.max_misses =
                std::min(unique_max, std::max(0, cache->experts - cache->min_occupied_slots));
            if (!c.is_measuring() && use_cache) {
                hit_work.tiles = static_cast<kernels::moe::TileDesc*>(hit_ws.data);
                hit_work.tiles_n = reinterpret_cast<std::int32_t*>(hit_work.tiles + max_tiles);
                miss_work.tiles = static_cast<kernels::moe::TileDesc*>(miss_ws.data);
                miss_work.tiles_n = reinterpret_cast<std::int32_t*>(miss_work.tiles + max_tiles);
                auto* miss_exp = static_cast<std::int32_t*>(exp_ws.data);
                auto* miss_exp_n = miss_exp + shape.experts;
                miss_ctx.miss_experts = miss_exp;
                miss_ctx.miss_exp_n = miss_exp_n;
                kernels::moe::cache::split_tiles(*cache, work, hit_work.tiles, hit_work.tiles_n,
                                                 miss_work.tiles, miss_work.tiles_n, miss_exp,
                                                 miss_exp_n, c.stream);
            }
        }
        const MissContext* miss_ptr = reserve_split ? &miss_ctx : nullptr;
        run_prefill_stage(c, experts, experts.w13_format, experts.gate_up, true, x_u16, tokens,
                          shape.hidden, tokens, hit_work, miss_ptr, act_u16, f, shape,
                          kernels::moe::wgemm_gate_up_fp8, kernels::moe::wgemm_gate_up_q8,
                          kernels::moe::wgemm_gate_up_int8, kernels::moe::wgemm_gate_up);
        run_prefill_stage(c, experts, experts.w2_format, weights::GateUpLayout::interleaved, false,
                          act_u16, tokens * shape.top_k, shape.inter, tokens, hit_work, miss_ptr,
                          down_u16, f, shape, kernels::moe::wgemm_down_fp8,
                          kernels::moe::wgemm_down_q8, kernels::moe::wgemm_down_int8,
                          kernels::moe::wgemm_down);
    }

    if (!c.is_measuring()) {
        kernels::moe::combine(down_u16, wts.data, tokens,
                              reinterpret_cast<std::uint16_t*>(out.data), c.stream, shape);
    }
}

}  // namespace seppia::nn
