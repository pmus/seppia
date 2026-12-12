# Optimization plan: the two 27% kernels

Status: **in progress**. Written 2026-12-12 after the phase map in
[RTX_3060.md](RTX_3060.md) showed where 128K prefill time actually goes.

## What is on the table

Measured on `Qwen4-35B-A3B UD-IQ2_XXS`, RTX 3060 12 GiB (sm_86, 28 SM),
prompt 125 872 tokens, prefill window **50.693 s** (nsys, `/tmp/cur.sqlite`):

| kernel | time | share | occupancy | limitation |
|---|---:|---:|---|---|
| `wgemm_q8_kernel` (up, tile_m=128) | 13.635 s | 26.9% | **1 block/SM** | 201 regs x 256 thr, 70 KiB smem |
| `wgemm_q8_kernel` (down, tile_m=64) | (in above) | | **1 block/SM** | 154 regs x 256 thr, 50 KiB smem |
| `gqa_prefill_sparse_tc` | 9.837 s | 19.4% | 2 blocks/SM | 172–199 regs x 128 thr, 37 KiB smem |
| `prefill_scan_wy` | 3.077 s | 6.1% | — | 145 regs x 128 thr, 43.7 KiB smem |

`wgemm` achieves 18.6 TFLOPS = **36% of the card's bf16 peak**. Attention is
lower still. Both have headroom, and both need kernel work, not flags.

## Why the usual escape hatches are closed — and one that is not

* `moe_mma` (block-scaled MMA): needs `cc >= 120`. Closed on sm_86.
* PDL: `has_pdl = (cc >= 90)`. Closed.
* `l2_hints`: **gated on the CUDA toolkit, not the SM** —
  `src/kernels/common/l2.cuh` requires `__CUDACC_VER_MINOR__ >= 4` inside
  CUDA 13 ("13.1 left cache_hint operands uninitialized on some fills"), and
  `device.cpp:77` requires `CUDART_VERSION >= 13040`. This build uses
  **CUDA 13.3** (`CMAKE_CUDA_COMPILER=/usr/local/cuda-13.3/bin/nvcc`), so
  `SEPPIA_L2_HINTS == 0` and the whole hint path compiles out on *every* card.
  The runtime message `l2_hints=OFF(requires sm_89+)` is therefore misleading:
  the card is not the reason. Bumping the toolkit to 13.4 reopens this for
  `gemv`/`router`/`up` — but `wgemm.cu` does not use `l2::` at all, so it
  would not touch the MoE expert path.

## P1 — `wgemm` occupancy: 1 -> 2 blocks/SM (primary)

Occupancy is bounded by registers, not smem:

```
up   tile_m=128: 201 regs x 256 thr = 51456 -> 1 block   (smem also allows only 1)
down tile_m=64 : 154 regs x 256 thr = 39424 -> 1 block   (smem allows 2)
```

Two blocks need `regs <= 128`. `__launch_bounds__(k_nt, min_blocks)` already
forces this for some formats, but `wgemm.cu:1419` yields `min_blocks = 1` for
`is_iq_int8_format(fmt)` — which is our `iq2_xxs`/`iq2_xs`/`iq2_s`.

Steps:
1. Add an env override for `tile_m` (`SEPPIA_WGEMM_TILE_M`), defaulting to the
   current heuristic, so tile choice can be A/B'd without rebuilding.
2. Measure `tile_m` in {32, 64, 128} per mode on the real 128K prompt.
3. Only then try forcing `min_blocks = 2` for iq2 at `tile_m = 64` and check
   for register spills (ptxas reports `spill stores/loads`).

Expected: unknown until step 2. If 2 blocks/SM lands without spilling, the
latency-hiding gain is real but bounded by memory traffic per tile; a 10-20%
improvement on the down half would be **1-2% of prefill**. Not a promise.

### Step 2 result (2026-12-12 03:32, one run per config)

`SEPPIA_WGEMM_TILE_M` sweep on the real prompt, same binary, `--prefill-chunk 8192`:

| tile_m | prefill | tok/s | vs heuristic |
|---:|---:|---:|---:|
| 0 (heuristic: up=128, down=64) | 51.111 s | 2446 | — |
| 32 | 56.259 s | 2224 | **+10.1% slower** |
| 64 | 53.049 s | 2358 | **+3.8% slower** |
| 128 | 50.770 s | 2463 | −0.67% faster |

Read this as two findings, only one of which is solid:

1. **The tunable matters a lot, and the heuristic is already near-optimal.**
   `32` and `64` are 10% and 3.8% slower — far outside noise, so the choice is
   real work, not a footnote.
2. **The 0.67% win from `128` is NOT established.** One run per config, and the
   six-config sweep on the same host showed a 0.4% spread between identical
   settings. 0.34 s needs repeats before it can be claimed.

Whether `down` actually receives `tile_m=128` under the override is also
unverified: a rough smem estimate says it does not fit (102 KiB vs a 99 KiB
limit), but the profile shows `up` running at 70 KiB with `tile_m=128`, so that
estimate is wrong and proves nothing. A one-line log of the chosen `tile_m`
per mode would settle it, and is cheaper than another nsys capture.

**Next step for P1:** repeat `0` vs `128` three times each before any number
goes into `docs/RTX_3060.md`, and add the `tile_m` log line.

### P1 closed (2026-12-12 05:32): `down` does get 128

`SEPPIA_WGEMM_STATS=1` now prints the chosen `tile_m` once per (mode, format).
Six runs on the real prompt, three per arm, all with the log on:

| run | env | up | down | smem | prefill |
|---|---|---|---|---|---|
| rep1 | 0 | 128 | **128** | 71,680 | 50.502 s |
| rep1 | 128 | 128 | 128 | 71,680 | 50.676 s |
| rep2 | 0 | 128 | **128** | 71,680 | 50.719 s |
| rep2 | 128 | 128 | 128 | 71,680 | 50.771 s |
| rep3 | 0 | 128 | **128** | 71,680 | 50.791 s |
| rep3 | 128 | 128 | 128 | 71,680 | 50.771 s |

`down` reaches `tile_m=128` in **every** run, including the `env=0` arm, because
the heuristic itself now returns 128 there — that is the change from `f73ef7c`.
The A/B is therefore degenerate: both arms run the same configuration, and the
0.13% spread between them is noise, exactly as expected.

This run neither confirms nor refutes the 1.14% below; that number comes from
the earlier `ab3` sweep, taken with the older binary where `heur` still chose
`down=64`.

Control that the log is honest — `SEPPIA_WGEMM_TILE_M=64` must show 64:

```
mode=up   fmt=17 tile_m=64 (heur=128 env=64) smem=51200
mode=down fmt=18 tile_m=64 (heur=128 env=64) smem=51200
prefill = 52.603 s
```

It does: `env` overrides `heur`, `smem` drops to 51,200, and the result is 3.7%
slower, consistent with the earlier 3.8% for `tile_m=64`.

Consolidated picture:

| up | down | prefill |
|---:|---:|---:|
| 128 | 128 | 50.67 s (current default) |
| 128 | 64 | 51.31 s (old default, −1.14%) |
| 64 | 64 | 52.60 s (−3.7%) |

To isolate `down` again on this binary a `down`-only override is needed; a
global `SEPPIA_WGEMM_TILE_M` moves both halves, so it cannot reproduce the old
comparison.

Risk: register pressure causes spills -> slower. Reverted by the env default.

## P2 — `tile_m` from the routing distribution, not the batch size

`wgemm.cu:1843` picks `tile_m` from `avg_pairs = tokens*top_k/experts`:

```cpp
tile_m = (tr == 32) ? 32 : ((k_is_up && avg_pairs > 32 && fits) ? 128 : 64);
```

`down` therefore **never uses 128**, and the choice is a pure average: with
`top_k=8` over 256 experts every expert is hit, but per-expert row counts
differ. RaMP (arXiv 2604.26039, 2026) reports that dispatching from batch size
alone "leaves 10-70% of kernel throughput unrealized"; SonicMoE
(arXiv 2512.14080) makes the same point for padding waste in grouped GEMM.

Steps: dump the per-expert row histogram for one chunk (device counter, or a
host-side replay of the router), then decide whether a per-tile `tile_m` or
tighter padding is worth it. This is the item with the largest *potential* and
the largest uncertainty.

## P3 — padding blocks in the grid

`row_tiles = ceil(tokens*top_k/tr) + experts` adds `experts` empty row-tiles
per column tile: 2048 of 6144 blocks for `up`, 4096 of 12288 for `down`
(**33%**). They exit early on `tile_idx >= tiles_n`, so the cost is a block
launch plus a load, not the GEMM. Measured floor for the whole grid is small;
listed here so nobody re-derives it. Deprioritised.

## P4 — `gqa_prefill_sparse_tc`, 9.837 s / 19.4%

Already 2 blocks/SM. The inner loop is

```cpp
const int kv_cta_end = min(pos0 + row_hi/gqa + 1, kv_len);
for (int j0 = 0; j0 < kv_cta_end; j0 += k_pf_bc)     // k_pf_bc = 32
```

i.e. a causal walk over the whole prefix for the *dense* kernel, in 32-wide KV
tiles, with `cp.async` staging and a `__syncthreads()` per tile. Candidates,
cheapest first:
1. widen `k_pf_bc` (more KV per sync) with the smem freed by 2 blocks/SM;
2. skip fully-masked tiles above `qpos_cta_min` instead of relying on the mask;
3. only then consider a block-sparse variant (FlashPrefill V2, arXiv 2608.19758;
   LiteTopK, arXiv 2607.11976).

## P5 — `prefill_scan_wy`, 3.077 s / 6.1%

`k_chunk = 32` in `src/kernels/gdn/prefill.cu`. The kernel is one config
(145 regs, 43.7 KiB static smem, grid (32,4)). A larger chunk trades smem for
fewer launch/prefix-scan steps. Cheap experiment, low ceiling (6%).

## Ground rules

* Every change is behind an env flag with the old behaviour as default.
* A change ships only with a test that fails without it (`tests/l0/` has
  `kernels_moe_experts.cpp` and `kernels_gqa_qsa.cpp` to extend).
* Numbers go into `docs/RTX_3060.md` only after a measured A/B on the same
  prompt, both paths reported (engine `perf` line and client wall).
* Restarting the production service is a separate decision from building.
