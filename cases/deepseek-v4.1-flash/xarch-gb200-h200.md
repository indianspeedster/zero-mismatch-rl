# DeepSeek-V4.1-Flash: Cross-Arch (GB200 ↔ H200) and Hopper Cross-SKU (H20-3e ↔ H200)

*Contributors: Zhen Guo (NVIDIA), Qiaorui Chen (NVIDIA), Yan Bai (NVIDIA), and Ao Shen (Inferact). Companion blog PR: [vllm-project/vllm-project.github.io#472](https://github.com/vllm-project/vllm-project.github.io/pull/472).*

Bitwise-identical forward inference (`0 bit diff`) for the full 552B **DeepSeek-V4.1-Flash** model (40 layers, 384 routed experts, `E_local=48`, vocab `129,280`) across heterogeneous NVIDIA GPUs:

1. **Cross-generation (GB200 SM100 ↔ H200 SM90)**: full-model `DP8/EP8` forward parity under pure framework defaults (`FULL_AND_PIECEWISE` CUDA graphs, `kv=auto`), plus same-trace exclusive attribution and an asymmetric emulation study (Route B).
2. **Same-generation Hopper cross-SKU (H20-3e 143 GB ↔ H200 141 GB)**: operator, selected-token, and full-vocab `129,280`-dim parity under native batched `TP8/EP8` and `DP8 ↔ PCP8`.
3. **Cross-cluster delta weight sync (`sparse_disk/2`)**: lossless XOR + Zstd weight transfer ([aoshen02/vllm#373](https://github.com/aoshen02/vllm/pull/373)) shipped on the vLLM branch and validated independently on AMD MI350X ↔ NVIDIA H200.

## Status and scope

| Item | Value |
|---|---|
| Rollout / forward parity | Pure-default vLLM (`FULL_AND_PIECEWISE` CUDA graphs, `kv=auto`, no CLI overrides): add `VLLM_BATCH_INVARIANT=1` (same-gen) and `VLLM_BI_CROSS_ARCH=1` (GB200 ↔ H200) |
| GB200 ↔ H200 evidence | `101/101` operator SHA-256 digests match; 8× H200 `DP8` (51 default graphs/rank) ↔ 8× GB200 `PCP8` teacher-forced prefill: **`0/240` position diffs, `0/480` full-vocab (129,280-dim FP32) tensor diffs**, `0/12` CP8 reorder diffs |
| H20-3e ↔ H200 evidence | `101/101` operator digests; `0/3,072` selected-token diffs per mode across all three same-build modes; `600/600` full-vocab (`480` decode + `120` prefill) capture SHA-256 matches |
| Independent `sparse_disk/2` sync | Validated independently on AMD MI350X ↔ NVIDIA H200 (full 552B 40-layer 2-step RL): `7,328 / 15,590` unchanged tensors skipped; `48.81 → 7.71 GiB` (`6.33×`) lossless across `321` `.sdz` shards; `0` SHA mismatches across `8/8` EP ranks; Step 1 `ppo_kl == 0.0` |
| Known limits | **Forward parity only on GB200 ↔ H200** (no independent Megatron backward or GB200 ↔ H200 weight sync yet). **Cross-arch TPOT overhead (`+52%` to `+148%`)** does not yet meet a `≤ 20%` target. **Standard 96 GB H20** native-batch validation remains pending (H20-3e 143 GB does not substitute for standard H20 sign-off). |

## Code branches

- **vLLM (cross-arch SM90 ↔ SM100 + Hopper BI + `sparse_disk/2`)**: [`vllm/deepseek-v4.1-flash-xarch`](../../tree/vllm/deepseek-v4.1-flash-xarch) ([changes](../../commit/vllm/deepseek-v4.1-flash-xarch)) — pinned on upstream `vllm-project/vllm@203b1554d0` (`vLLM 0.35.0rc1`).
- **Route B standalone benchmark (GB200 emulating H200 production Humming)**: [`perf/deepseek-v4.1-flash-humming-k256`](../../tree/perf/deepseek-v4.1-flash-humming-k256) ([changes](../../commit/perf/deepseek-v4.1-flash-humming-k256)) — adds `benchmarks/kernels/humming_k256/` (K256 sprint + Layer-6 single-EP-shard replay) on top of `vllm/deepseek-v4.1-flash-xarch`.

Clone just the vLLM branch:

```bash
git clone --single-branch -b vllm/deepseek-v4.1-flash-xarch https://github.com/vllm-project/zero-mismatch-rl.git
```

## 1. Cross-generation: GB200 (SM100) ↔ H200 (SM90)

### Route A: Symmetric Unified Protocol (`VLLM_BI_CROSS_ARCH=1`)

Hopper FP8 Tensor Cores (`wgmma.e4m3`, class `Q`, `F=13`, 14-bit output truncation) and Blackwell FP8 Tensor Cores (`tcgen05.e4m3`, class `T`, `F=25`) cannot align natively. Route A runs a shared deterministic operator set on both SM90 and SM100 (shared Dense/MoE arithmetic + fixed `CHUNK_KV=256` Split-KV Sparse MLA + fixed-order EP combine).

- **Numerical contract**: `VLLM_BI_CROSS_ARCH=1` guarantees cross-arch **`0 bit diff`** on the selected shared arithmetic path, not infinite-precision exact-RN (`0 ULP`) dot product. On a constructed witness using real layer-0 `wq_a` weights and synthetic BF16 activations with a single nonzero `K=32` block (all 32 activation bytes preserved losslessly by the quantizer), the exact post-quantization scaled integer dot is `-23.0625014...` (nearest BF16 `-23.125`, `0xc1b9`) while both H200 and GB200 return `-23.0` (`0xc1b8`, 1 ULP).

#### Pure-default `DP8/EP8` serving overhead

Measured on 8× H200 and 8× GB200 with identical CLI flags (`FULL_AND_PIECEWISE` CUDA graphs, `kv=auto`), toggling only `VLLM_BATCH_INVARIANT=1 VLLM_BI_CROSS_ARCH=1` (per-rank concurrency verified saturated across all 8 DP ranks):

| Workload (`per-rank` / `aggregate` concurrency) | 8× H200 (TPOT / Latency Δ / Measured Output TPS Δ) | 8× GB200 (TPOT / Latency Δ / Measured Output TPS Δ) |
|---|---|---|
| Pure Decode `pr=8 (agg=64)` | `14.64 → 22.76 ms` (**`+55.4%`** / **`-36.8%`**) | `9.49 → 16.59 ms` (**`+74.8%`** / **`-43.3%`**) |
| Pure Decode `pr=32 (agg=256)` | `22.47 → 35.73 ms` (**`+59.0%`** / **`-35.9%`**) | `11.86 → 25.10 ms` (**`+111.7%`** / **`-54.0%`**) |
| Pure Decode `pr=64 (agg=512)` | `28.54 → 52.71 ms` (**`+84.7%`** / **`-44.0%`**) | `13.77 → 34.14 ms` (**`+147.9%`** / **`-58.9%`**) |
| `1K/4K` (`pr=8 / 32`, `agg=64 / 256`) | `14.21→21.60` / `23.79→37.60` (**`+52.0% / +58.0%`**, TPS **`-36.3% / -39.6%`**) | `9.27→16.35` / `11.57→25.35` (**`+76.5% / +119.1%`**, TPS **`-46.4% / -57.5%`**) |
| `8K/1K` (`pr=1 / 4 / 8`, `agg=8 / 32 / 64`) | `11.03→16.62` / `12.68→22.34` / `15.02→35.16` (**`+50.7% / +76.2% / +134.1%`**, TPS **`-45.7% / -59.6% / -68.0%`**) | `7.89→13.78` / `8.60→17.67` / `9.42→22.05` (**`+74.7% / +105.5% / +134.0%`**, TPS **`-52.6% / -65.4% / -71.6%`**) |

#### Same-trace 40-layer exclusive attribution (`pr=64`, `agg=512`)

- **H200 (single-rank DP7 same-trace Sweep-Line, `11/12` decode steps, `32.24 → 55.99 ms`, `+23.75 ms`)**: `MoE (+12.34 ms)` + `Dense (+5.79 ms)` + `EP (+3.84 ms)` account for **`+21.97 ms` (`92.5%`)**; Attention in this decode window is `7.22 → 7.01 ms` (`-0.21 ms`). An 8-rank barrier skew-injection control confirms the EP delta comes from MoE straggler arrival skew (`+5.01 ms`).
- **GB200 (8-rank mean full-step exclusive trace, `14.079 → 35.404 ms`, `+21.325 ms`)**: Exclusive `MoE_GEMM = 10.467 ms` (`+5.849 ms`) + `Dense_GEMM = 7.447 ms` (`+5.531 ms`) = `17.913 ms`, while **non-GEMM already totals `17.491 ms`** (`Attention/KV/Indexer 5.443 ms` [+4.245], `EP/DP Comm 4.442 ms` [+2.218], `mHC/Norm/Engram 2.418 ms` [+1.954], `Overlap 1.931 ms`). Thus reaching `≤ 20%` requires co-optimizing both precision/scale layout and non-GEMM ops.

### Route B: Asymmetric Emulation (GB200 Emulating H200 Production Humming)

Keeping H200 on full-speed `humming 0.1.20` K128 WGMMA (`use_batch_invariant=True` disables Stream-K at `+0.7%` prefill cost) and reproducing Hopper class `Q` K32 truncation bit-for-bit on GB200 (`perf/deepseek-v4.1-flash-humming-k256`).

> Scope: Layer-6 routed MoE measurements below replay **real 552B checkpoint `layers.6` weights + synthetic Gaussian activations + a single EP shard (`E_local=48 / 384` experts)**, not full 40-layer live-request activations.

| Layer-6 Replay (Real Weights + Synthetic Gaussian + 1 EP Shard) | H200 `BI=0` / `BI=1` (Graph) | GB200 Native FP8-128 / UMMA | GB200 Exact Best (Graph) | GB200 vs Native (FP8-128 / UMMA) | Cross-Arch Bit Diffs |
|---|---:|---:|---:|---:|---|
| `bs8` (`M=34`, 18/48 E) | `148.6 / 173.5 µs` | `186.2 / 125.3 µs` | **`624.9 µs`** | **`3.36×`** / `4.99×` | `0 / 133,120` |
| `bs32` (`M=150`, 28/48 E) | `239.9 / 281.4 µs` | `280.4 / 173.4 µs` | **`2021.2 µs`** *(f2i_stream)* | **`7.21×`** / `11.66×` | `0 / 634,880` |
| `bs64` (`M=306`, 34/48 E) | `329.3 / 356.6 µs` | `369.7 / 204.9 µs` | **`3812.7 µs`** | **`10.31×`** / `18.61×` | `0 / 1,223,680` |
| `prefill` (`M=1608`, 39/48 E) | `826.6 / 832.6 µs` | `981.0 / 491.7 µs` | **`17881.0 µs`** | **`18.23×`** / `36.37×` | `0 / 6,589,440` |

Zero-spill streaming `f2i_stream` + off-diagonal `tcgen05` `HMNMX2` hybrid dispatch speeds up v0 by `2.90×–3.48×` with `0 / 8,581,120` BF16 diffs, already reaching **`71.6%`** of GB200's `F2I.RZ` silicon ceiling (`98B K32-slabs/s`, absolute prefill floor `~12.8 ms`).

## 2. Same-generation Hopper cross-SKU: 8× H20-3e ↔ 8× H200

> Hardware SKU boundary: covers the **143 GB HBM3e H20-3e ↔ 141 GB H200** comparison. **Standard 96 GB H20** native-batch validation remains pending.

- **Parity (`TP8/EP8` native batched & `DP8 ↔ PCP8`)**: `101/101` operator SHA-256 digests match; across all three same-build modes (`c6439ff` native BI with `HummingIndexedExperts`, `vllm/deepseek-v4.1-flash-xarch` `CROSS_ARCH=0`, and `CROSS_ARCH=1`), **`3,072/3,072` selected positions per mode** match bit-for-bit across H20-3e and H200 (mixing modes or builds diverges on all `3,072/3,072` positions). Under `CROSS_ARCH=1` `DP8 ↔ PCP8`, all **`600/600` full-vocab capture files** (`480` decode + `120` prefill) match H200 by SHA-256. Same-engine DAPO scoring inside each SKU verified `0 / 12,288` per mode (`0 / 36,864` total, `KL = 0.0`).
- **Serving cost (Group-E pure-default `DP8/EP8` on `vllm/deepseek-v4.1-flash-xarch`)**:

| Cluster (Full 552B `DP8/EP8`) | Metric & Scope | `BI=0` Default | `BI=1` Native (`CROSS_ARCH=0`) | `BI=1 + CROSS_ARCH=1` |
|---|---|---:|---:|---:|
| **8× H20-3e** (143 GB) | Steady decode window `pr=64 (agg=512)` *(client `perf_counter` ÷ 40; derived window rate)* | `51.28 ms` *(9,985 tok/s)* | `80.45 ms` *(6,364 tok/s)* | `87.61 ms` *(5,844 tok/s)* |
| **8× H20-3e** (143 GB) | **E2E `8K→1K (agg=64)` measured output throughput** | **`2,318.0 tok/s`** | **`750.3 tok/s`** (`-67.6%`) | **`687.5 tok/s`** (`-70.3%`) |
| **8× H200** (141 GB) | Steady decode window `pr=64 (agg=512)` *(client `perf_counter` ÷ 40; derived window rate)* | `30.55 ms` *(16,758 tok/s)* | `49.23 ms` *(10,400 tok/s)* | `54.44 ms` *(9,406 tok/s)* |
| **8× H200** (141 GB) | **E2E `8K→1K (agg=64)` measured output throughput** | **`3,849.2 tok/s`** | **`1,391.6 tok/s`** (`-63.8%`) | **`1,215.5 tok/s`** (`-68.4%`) |

*(On H200 `64→256 (agg=512)`, native BI on this build regressed to `68.18 ms / 4,864 tok/s` vs cross-arch BI at `52.25 ms / 8,662 tok/s`; the `c6439ff` `HummingIndexedExperts` same-gen Hopper path was not included in this 3-arm table.)*

## 3. Independent delta weight sync: `sparse_disk/2`

Included on [`vllm/deepseek-v4.1-flash-xarch`](../../tree/vllm/deepseek-v4.1-flash-xarch) (from [aoshen02/vllm#373](https://github.com/aoshen02/vllm/pull/373)): block-level bitwise-XOR with adaptive `dense_fallback`, streaming `SDZ1` (Zstd) lossless compression, two-stage `stage_only` / `publish_diff` staging, and triple SHA-256 verification (`base_sha256`, `target_sha256`, `gpu_post_reload_sha256`). Validated independently in a full 552B 40-layer 2-step RL loop on **AMD MI350X ↔ NVIDIA H200** (`7,328 / 15,590` unchanged tensors skipped, `48.81 → 7.71 GiB` = `6.33×` lossless, `0` SHA mismatches across `8/8` EP ranks, Step 1 `ppo_kl == 0.0`).
