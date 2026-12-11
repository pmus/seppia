#pragma once

#include "core/host/os.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace seppia::models::qwen4::moe_host {

struct Plan {
    std::vector<int> slots;
    std::size_t host_bytes = 0;
    int experts = 0;
    int host_layers = 0;
    int cache_layers = 0;

    int slots_of(int layer) const noexcept {
        return layer >= 0 && static_cast<std::size_t>(layer) < slots.size()
                   ? slots[static_cast<std::size_t>(layer)]
                   : experts;
    }
    bool is_host(int layer) const noexcept { return slots_of(layer) == 0; }
    bool is_cached(int layer) const noexcept {
        const int s = slots_of(layer);
        return s > 0 && s < experts;
    }
};

inline constexpr std::size_t k_runtime_reserve_bytes = std::size_t{768} << 20;
inline constexpr std::size_t k_spec_reserve_bytes = std::size_t{576} << 20;

// Scratch the prefill forward pass allocates per token of the chunk:
//   up_act  = chunk * top_k * inter  bf16
//   moe_acc = chunk * hidden         f32
// plus the dense dequant / q8 staging buffers, which scale with chunk * hidden.
// For Qwen4 (top_k 8, inter 512, hidden 2048) that is ~16 KiB/token; 24 KiB keeps
// a margin for the widest path we dispatch.
// Prefill scratch needed per chunk token (rows of up_act/q8 codes + moe_acc).
// The plan subtracts this from the VRAM budget before sizing the expert cache,
// which is what lets a large prefill chunk coexist with the cache.
inline constexpr std::size_t k_prefill_scratch_bytes_per_token = std::size_t{48} << 10;

// The expert-cache plan used to reserve a flat runtime byte count and ignore the
// prefill scratch entirely. `--vram-budget auto` then filled every free byte with
// expert slots, so any chunk above the preset default died on the first large
// prompt: either at load (arena.cpp cudaMalloc) or mid-prefill
// (dequant.cu cudaGetLastError). Reserving chunk * per_token makes the plan
// shrink the cache instead, which is the behaviour the caller expects.
constexpr std::size_t reserve_bytes(std::size_t non_expert_bytes, std::size_t kv_bytes,
                                    bool has_spec, int chunk_tokens = 0) noexcept {
    const std::size_t per_token =
        static_cast<std::size_t>(env::integer_or("SEPPIA_PREFILL_SCRATCH_KIB", 48)) << 10;
    const std::size_t scratch =
        chunk_tokens > 0
            ? static_cast<std::size_t>(chunk_tokens) * per_token
            : std::size_t{0};
    return non_expert_bytes + kv_bytes + k_runtime_reserve_bytes +
           (has_spec ? k_spec_reserve_bytes : std::size_t{0}) + scratch;
}

Plan plan(std::span<const std::size_t> expert_bytes, int experts, int min_slots,
          std::size_t resident_bytes, std::size_t budget_bytes,
          std::optional<std::size_t> host_request_bytes);

}  // namespace seppia::models::qwen4::moe_host
