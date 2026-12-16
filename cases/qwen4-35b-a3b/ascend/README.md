# Qwen4-35B-A3B on Ascend 950DT (verl + FSDPTurbo)

Zero-mismatch RL for [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) on **Huawei Ascend 950DT** using `vLLM` + `vLLM Ascend` for rollout and `verl` + `FSDPTurbo` for training: across 50 online GRPO updates on DAPO-Math-17K, rollout and trainer log-probs match bit-for-bit in FP32 at **both** policy boundaries (`0 / 6,357,616` valid response positions).

This case documents a separate Ascend 950DT stack from the GB200 [mLite + SkyRL case](../README.md) and the MI355X [ROCm case](../rocm.md). See [`recipe.md`](recipe.md) for reconstruction steps, dataset digests, mismatch triage, and serving benchmark setup.

## Status

| Item | Value |
|---|---|
| Hardware | 8 × Huawei Ascend 950DT (2 × TP4 `vLLM Ascend` rollout replicas + 8-rank `FSDPTurbo` FSDP8 / EP8 trainer; 4 × Ascend 950DT for single-replica serving bench) |
| Rollout | `vLLM` + `vLLM Ascend`, BF16 weights, TP4 per replica, chunked prefill (`max_num_batched_tokens=8192`), `FULL_DECODE_ONLY` graphs (`[4, 8, 12, 16, 24, 32, 48, 56, 64]`), prefix caching off, `processed_logprobs` |
| Trainer | `verl` + `FSDPTurbo` (FSDP8, EP8, VP8 for PLE N-gram embeddings, `use_remove_padding=True`, `ppo_micro_batch_size_per_gpu=1`), independent old-policy forward |
| Evidence (`align6645`) | **50 online GRPO updates on DAPO-Math-17K** (16 prompts × 5 responses/step, `1K` prompt / `2K` response): **`0 / 6,357,616`** FP32 bit mismatches at rollout vs. old policy and **`0 / 6,357,616`** at old policy vs. actor |
| Control (`Native + R3`) | Same prompt batches with route replay: passed old policy vs. actor (`0 / 6,470,834`), but differed at rollout vs. old policy on **`4,097,640 / 6,470,834` (`63.32%`)** valid positions across all 50 steps |
| Fixed-length rollout overhead | 4 × Ascend 950DT (TP4, BF16, `align6645` vs. `align0000`): **`+3.50%`** (`c=32`) and **`+1.93%`** (`c=64`) wall time on `1K → 2K`; **`+10.05%` to `+16.78%`** on `8K → 1K` |
| Weight sync check | Sampled layer-0 `attn_hyper_connection` weights (`hc_norm`, `input_mix_weight_up`, and rollout `_textgr_gamma` equality) across all 8 inference processes for all 51 policy versions (init + 50 updates) |

## What was aligned on Ascend 950DT

The `align6645` implementation spans four open PRs ([vLLM #74303](https://github.com/vllm-project/vllm/pull/74303), [vLLM Ascend #26143](https://github.com/vllm-project/vllm-ascend/pull/26143), [verl #9247](https://github.com/verl-project/verl/pull/9247), and [FSDPTurbo !569](https://gitcode.com/Ascend/FSDPTurbo/merge_requests/569)) and aligns the rollout and actor paths across the components that diverge on Ascend 950DT:

- **Gated DeltaNet (30 layers)**: [`q4_phase_gdn.py`](https://github.com/vllm-project/vllm-ascend/blob/7f70843d389a2d86b295c8291a33157d09951396/q4_phase_gdn.py) splits each prompt at the largest 32-token boundary leaving at least the final prompt token on the recurrent path (`prefix_length = max(0, (prompt_tokens - 1) // 32 * 32)`). Both rollout and actor run the chunk-aligned prompt prefix through the AscendC `chunk_gated_delta_rule_fwd` operator (`chunk_size=32`, `layout="BSND"`, `state_v_first=True`, `fused_gdn_gating_patch`) and run the remaining tail and decode tokens through `recurrent_gated_delta_rule`. Scheduled chunks that cross the 32-token boundary are rejected.
- **Qwen Sparse Attention (10 layers)**: [`q4_sparse29.py`](https://gitcode.com/Ascend/FSDPTurbo/blob/49ad3d201a294be6232fae98506a09aa0cf34f9c/q4_sparse29.py) computes actor selection indices from the actor's own hidden states, using dense indices through sequence length `2,048` and reusing the inference indexer on the longer sparse path (`> 2,048`). [`q4_attn27.py`](https://gitcode.com/Ascend/FSDPTurbo/blob/49ad3d201a294be6232fae98506a09aa0cf34f9c/q4_attn27.py) separates prompt rows from response rows and dispatches the backward pass to [`q4_sparse_backward.py`](https://gitcode.com/Ascend/FSDPTurbo/blob/49ad3d201a294be6232fae98506a09aa0cf34f9c/q4_sparse_backward.py).
- **Decode graph routing**: [`q4_decode_classes.py`](https://github.com/vllm-project/vllm/blob/4bd9008afc758b21fca755590368da055a578e21/q4_decode_classes.py) partitions `FULL_DECODE_ONLY` captured graphs (`sizes = {4, 8, 12, 16, 24, 32, 48, 56, 64}`) into three classes by host sequence length—`dense` (`max_end <= 2048`), `long` (`min_end > 2048`), and `general` (mixed batches crossing `2,048`)—keeping decode execution matched to the QSA regime boundary.
- **TP4 reduction order**: [`q4_tp_pairwise.py`](https://github.com/vllm-project/vllm/blob/4bd9008afc758b21fca755590368da055a578e21/q4_tp_pairwise.py) collects TP4 BF16 shards with `all_gather_into_tensor` and reduces them with a fixed-order pairwise Triton kernel (`((a + c).bf16 + (b + d).bf16).bf16`), matching the two BF16 rounding points on the actor side.
- **Independent scoring & policy publication checks**: `verl` preserves an independent old-policy forward pass (never overwriting it with rollout scores), audits both boundaries via [`q4_accept34.py`](https://github.com/verl-project/verl/blob/b5c15d4ea3dc1dae67effdcc984e48c4ff10b2f5/q4_accept34.py), and records layer-0 weight digests and `_textgr_gamma` sync state via [`q4_policy_witness.py`](https://github.com/verl-project/verl/blob/b5c15d4ea3dc1dae67effdcc984e48c4ff10b2f5/q4_policy_witness.py).

## Two-boundary verification

A trainer-only parity check is not sufficient to establish rollout-to-trainer alignment. This case enforces two separate FP32 bitwise checks at every step:

1. **Rollout vs. old policy**: compares the sampled token's `processed_logprobs` from vLLM against independent old-policy scoring in [`verl/trainer/ppo/v1/trainer_base.py`](https://github.com/verl-project/verl/blob/b5c15d4ea3dc1dae67effdcc984e48c4ff10b2f5/verl/trainer/ppo/v1/trainer_base.py). Copying rollout scores into the old-policy field would silently disable this boundary.
2. **Old policy vs. actor**: compares those old-policy scores against the gradient-enabled actor forward pass in [`verl/workers/utils/losses.py`](https://github.com/verl-project/verl/blob/b5c15d4ea3dc1dae67effdcc984e48c4ff10b2f5/verl/workers/utils/losses.py) immediately before the optimizer step.

The [audit hook](https://github.com/verl-project/verl/blob/b5c15d4ea3dc1dae67effdcc984e48c4ff10b2f5/q4_accept34.py) selects valid response positions, rejects non-finite values, and compares FP32 bit patterns directly via contiguous `int32` views with zero numerical tolerance.

| Run | Rollout vs. old policy | Old policy vs. actor |
|---|---:|---:|
| Native with R3 route replay | `4,097,640 / 6,470,834` (`63.32%`) | `0 / 6,470,834` |
| `align6645` | **`0 / 6,357,616`** | **`0 / 6,357,616`** |

- Counts sum over steps 1–50 (80 responses per step at each boundary; the two columns inspect the same responses and their denominators must not be added).
- `Native + R3` passed the trainer-only boundary on every step while disagreeing with rollout on every step (`63.32%` of valid response tokens).
- Both runs recorded a positive gradient norm on all 50 updates and passed sampled weight-publication checks across all 8 inference processes for all 51 policy versions.

## Rollout cost (Ascend 950DT)

### Fixed-length serving benchmark (4 × Ascend 950DT, TP4)

Controlled single-replica benchmark on the same host within one boot (`BF16`, `TP4`, `max_num_seqs=64`, `max_num_batched_tokens=8192`, chunked prefill on, prefix caching off, `FULL_DECODE_ONLY` graphs), comparing `align6645` against the unaligned baseline image (`align0000`). See [`recipe.md`](recipe.md#fixed-length-rollout-benchmark) for `vllm bench serve` flags.

| Workload (`1K = 1,024`) | Concurrency | `align0000` | `align6645` | Wall-time change |
|---|---:|---:|---:|---:|
| `1K → 2K` | 32 | `2,188.8 tok/s` (`29.942 s`) | `2,114.7 tok/s` (`30.990 s`) | **`+3.50%`** (`96.6%` throughput) |
| `1K → 2K` | 64 | `3,523.5 tok/s` (`37.199 s`) | `3,456.6 tok/s` (`37.919 s`) | **`+1.93%`** (`98.1%` throughput) |
| `8K → 1K` | 1 | `94.8 tok/s` (`10.797 s`) | `86.2 tok/s` (`11.882 s`) | **`+10.05%`** (`90.9%` throughput) |
| `8K → 1K` | 32 | `1,505.8 tok/s` (`21.761 s`) | `1,312.2 tok/s` (`24.972 s`) | **`+14.75%`** (`87.1%` throughput) |
| `8K → 1K` | 64 | `2,037.1 tok/s` (`32.172 s`) | `1,744.4 tok/s` (`37.570 s`) | **`+16.78%`** (`85.6%` throughput) |

Each row is one measured batch after warmup with `batch_size = concurrency`, zero failed requests, and verified identical ordered input hashes. Throughput is derived as `concurrency × output_tokens / duration`; wall-time percentage change uses unrounded durations (`100 × (align6645 / align0000 - 1)`), where positive values indicate a slower batch. Keeping the 32-token chunked AscendC GDN prefill path keeps `8K → 1K` overhead within `10–17%`, while decode-heavy `1K → 2K` overhead is `1.9–3.5%`.

### Online RL rollout time (8 × Ascend 950DT, 2 × TP4)

| Metric | Native with R3 | `align6645` | Relative change |
|---|---:|---:|---:|
| Mean rollout time per update (`timing_s/gen`, steps 2–50) | `34.908 s` | `33.391 s` | **`-4.35%`** |

Both arms used the same prompt batches and `FULL_DECODE_ONLY` graphs, but sampled responses independently; Native enabled R3 route replay and prefix caching, whereas `align6645` disabled prefix caching. Because the two recipes differ in both caching and generated lengths, the `-4.35%` difference reflects the whole-recipe wall time rather than a single switch.

## Source PRs

| Component | PR / MR | Pinned head commit | Role |
|---|---|---|---|
| `vllm` | [vLLM #74303](https://github.com/vllm-project/vllm/pull/74303) | [`4bd9008`](https://github.com/vllm-project/vllm/commit/4bd9008afc758b21fca755590368da055a578e21) | Decode graph class routing (`q4_decode_classes.py`), TP4 pairwise reduction (`q4_tp_pairwise.py`) |
| `vllm-ascend` | [vLLM Ascend #26143](https://github.com/vllm-project/vllm-ascend/pull/26143) | [`7f70843`](https://github.com/vllm-project/vllm-ascend/commit/7f70843d389a2d86b295c8291a33157d09951396) | Phase-split 32-token GDN prefix/recurrent prefill (`q4_phase_gdn.py`) and sparse row dispatch |
| `verl` | [verl #9247](https://github.com/verl-project/verl/pull/9247) | [`b5c15d4`](https://github.com/verl-project/verl/commit/b5c15d4ea3dc1dae67effdcc984e48c4ff10b2f5) | Independent old-policy scoring, two-boundary audit (`q4_accept34.py`), policy witness (`q4_policy_witness.py`), launcher (`run_qwen4.sh`) |
| `FSDPTurbo` | [FSDPTurbo !569](https://gitcode.com/Ascend/FSDPTurbo/merge_requests/569) | [`49ad3d2`](https://gitcode.com/Ascend/FSDPTurbo/commit/49ad3d201a294be6232fae98506a09aa0cf34f9c) | Actor QSA index selection (`q4_sparse29.py`), prompt/response split (`q4_attn27.py`), sparse backward (`q4_sparse_backward.py`) |

## Data provenance and caveats

- **Provenance**: Online results come from the 50-update DAPO-Math-17K GRPO run (runtime snapshot `1ae6be46e9c9105282f92ec4ba609464d238942b` for `align6645`). Dataset commit and SHA-256 digests are recorded in [`recipe.md`](recipe.md#training-data).
- **Scope**: This contribution adds documentation only; raw prompts, trajectories, per-update logs, tensors, serving traces, and the `align0000` baseline image are not bundled.
- **Verification limits**: The four public source revisions were split from the runtime snapshot after the historical experiment (omitting compiled binaries and replacing private paths in five files) and have not yet been re-trained together end-to-end. Positive grad norms and sampled layer-0 weight checks do not establish backward gradient parity or full-tensor weight equality; fixed-length serving results report one measured batch per workload (no run-to-run variance estimate); exact binary identities, clean-build replay, and checkpoint resume remain unverified.
