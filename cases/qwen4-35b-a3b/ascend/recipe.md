# Qwen4-35B-A3B Ascend 950DT Recipe

## Hardware & Topology

- **Hardware**: 8 × Huawei Ascend 950DT (online RL); 4 × Huawei Ascend 950DT (single-replica TP4 serving benchmark)
- **Placement (online RL)**: Colocated 8-NPU setup (`2 ×` TP4 `vLLM Ascend` rollout replicas with `free_cache_engine=True` and `8`-rank `FSDPTurbo` trainer with `FSDP=8`, `EP=8`, `VP=8` for PLE N-gram embeddings, `CP=1`)
- **Weights**: Full 40-layer BF16 `Qwen4-35B-A3B` checkpoint (both online arms started independently from the same weights; `align6645` runtime snapshot `1ae6be46`)

## Source setup

Check out the four PR heads as sibling directories named `vllm`, `vllm-ascend`, `verl`, and `FSDPTurbo`:

- [vLLM #74303](https://github.com/vllm-project/vllm/pull/74303) (`pull/74303/head`, [`4bd9008afc758b21fca755590368da055a578e21`](https://github.com/vllm-project/vllm/commit/4bd9008afc758b21fca755590368da055a578e21))
- [vLLM Ascend #26143](https://github.com/vllm-project/vllm-ascend/pull/26143) (`pull/26143/head`, [`7f70843d389a2d86b295c8291a33157d09951396`](https://github.com/vllm-project/vllm-ascend/commit/7f70843d389a2d86b295c8291a33157d09951396))
- [verl #9247](https://github.com/verl-project/verl/pull/9247) (`pull/9247/head`, [`b5c15d4ea3dc1dae67effdcc984e48c4ff10b2f5`](https://github.com/verl-project/verl/commit/b5c15d4ea3dc1dae67effdcc984e48c4ff10b2f5))
- [FSDPTurbo !569](https://gitcode.com/Ascend/FSDPTurbo/merge_requests/569) (`merge-requests/569/head`, [`49ad3d201a294be6232fae98506a09aa0cf34f9c`](https://gitcode.com/Ascend/FSDPTurbo/commit/49ad3d201a294be6232fae98506a09aa0cf34f9c))

Follow [`verl/tools/qwen4_alignment/README.md`](https://github.com/verl-project/verl/blob/b5c15d4ea3dc1dae67effdcc984e48c4ff10b2f5/tools/qwen4_alignment/README.md) with matching `torch_npu`, `fla_npu`, `cann_ops_transformer`, and a C++ toolchain to assemble the aligned runtime overlay and build the `TextGatedResidual` extension:

```bash
export ALIGN_RUNTIME="$PWD/aligned-runtime"
python3 verl/tools/qwen4_alignment/prepare.py "$PWD" "$ALIGN_RUNTIME" --check-only
python3 verl/tools/qwen4_alignment/prepare.py "$PWD" "$ALIGN_RUNTIME"
export PYTHONPATH="$ALIGN_RUNTIME${PYTHONPATH:+:$PYTHONPATH}"
```

The public checkouts omit compiled binaries and replace private paths in five files relative to the historical snapshot; they have not yet been trained together end-to-end after splitting.

## Training data

The DAPO-Math-17K training manifest records split `train` at revision `65877096c24ffa7abc4e4fa5edb95cf3413a5674` (`1,791,700` source rows, `17,917` converted examples, `17,907` retained after length filtering):

| Artifact | SHA-256 |
|---|---|
| Source file | `534375d6bb8630d22ab46a56e11f2ffec1d288d8f7d04099bc82d68948705941` |
| Converted Parquet | `017f06fb6be1e8a72d847bdc782130d2be9baadb5b801e850d440ae1480f36e2` |

These hashes identify the input dataset only, not online sampled responses.

## Online RL configuration and audit

1. **Data & launcher overrides**: Convert DAPO-Math-17K to the `verl` Parquet schema and supply the math reward function. Override `verl/run_qwen4.sh` defaults for data paths, sequence lengths, and step count:
   - `TRAIN_BATCH_SIZE=16`, `ROLLOUT_N=5` (`80` responses/update), `MAX_PROMPT_LENGTH=1024`, `MAX_RESPONSE_LENGTH=2048`, `TOTAL_TRAINING_STEPS=50`
   - Sampling: `temperature=1.0`, `top_p=1.0`, `calculate_log_probs=True` (`processed_logprobs`)
   - Rollout: `GEN_TP=4`, `enable_chunked_prefill=True`, `max_num_batched_tokens=8192`, `cudagraph_mode=FULL_DECODE_ONLY`, `enable_prefix_caching=False` (for `align6645`)
   - Optimization: GRPO (`algorithm.adv_estimator=grpo`), `kl_loss_coef=0.01`, `lr=1e-6`, `ppo_micro_batch_size_per_gpu=1`, `data.shuffle=False` (identical prompt order across arms)
   - Keep step 1 in parity totals; exclude step 1 from the reported timing window (`steps 2–50`).
2. **Evidence & fail-fast hooks**:
   ```bash
   export Q4_EXACT_EVIDENCE="$(mktemp -d "$PWD/qwen4-evidence.XXXXXXXX")"
   touch "$Q4_EXACT_EVIDENCE/FAIL_ON_NONZERO"   # omit when measuring a mismatching control
   export VLLM_BATCH_INVARIANT=0 HF_DEACTIVATE_ASYNC_LOAD=1
   MAX_PROMPT_LENGTH=1024 MAX_RESPONSE_LENGTH=2048 TOTAL_TRAINING_STEPS=50 \
     bash verl/run_qwen4.sh actor_rollout_ref.rollout.calculate_log_probs=True
   ```
   Verify that all workers inherit `PYTHONPATH` and `Q4_EXACT_EVIDENCE`, and confirm both `Q4_EXACT old` and `Q4_EXACT update` log lines appear on every step.
3. **Aggregation checks**: Verify all 80 rows at each boundary on every update and reject missing or duplicate rows even when the logged mismatch count is zero. Because the update hook may omit the step number, match update records against the independent old-policy scores and mask positions before aggregating. Keep raw evidence directories private.

## Where to investigate a mismatch

- **Fails at rollout vs. old policy right after a weight update**: Check weight publication first using [`q4_policy_witness.py`](https://github.com/verl-project/verl/blob/b5c15d4ea3dc1dae67effdcc984e48c4ff10b2f5/q4_policy_witness.py) (including `_textgr_gamma` equality on rollout workers) and compare identical prefixes before and after sync.
- **Diverges at the first generated token**: Hold the prefix fixed and inspect sparse index selection and prompt/response row order—[`q4_sparse29.py`](https://gitcode.com/Ascend/FSDPTurbo/blob/49ad3d201a294be6232fae98506a09aa0cf34f9c/q4_sparse29.py) (test both sides of the `2,048` length boundary), [`q4_attn27.py`](https://gitcode.com/Ascend/FSDPTurbo/blob/49ad3d201a294be6232fae98506a09aa0cf34f9c/q4_attn27.py), and [`q4_sparse_backward.py`](https://gitcode.com/Ascend/FSDPTurbo/blob/49ad3d201a294be6232fae98506a09aa0cf34f9c/q4_sparse_backward.py).
- **Batch- or padding-dependent drift**: Vary padding and decode graph capacity with valid tokens fixed, and trace [`q4_decode_classes.py`](https://github.com/vllm-project/vllm/blob/4bd9008afc758b21fca755590368da055a578e21/q4_decode_classes.py), [`q4_tp_pairwise.py`](https://github.com/vllm-project/vllm/blob/4bd9008afc758b21fca755590368da055a578e21/q4_tp_pairwise.py), and [`q4_phase_gdn.py`](https://github.com/vllm-project/vllm-ascend/blob/7f70843d389a2d86b295c8291a33157d09951396/q4_phase_gdn.py). Always re-verify both boundaries after a real optimizer step; equal forward scores alone do not certify backward correctness.

## Fixed-length rollout benchmark

Run `align0000` and `align6645` sequentially on the same 4 × Ascend 950DT host within one boot using identical server commands:

- 1 BF16 replica, `TP4`, `max_num_seqs=64`, `max_num_batched_tokens=8192`, chunked prefill on, prefix caching off, `FULL_DECODE_ONLY` graphs.
- Benchmark client: `vllm bench serve` against the OpenAI completions endpoint with a `timed_trace` input, `--num-prompts` and `--max-concurrency` both set to the listed concurrency, 1 warmup, `seed=42`, `temperature=1`, `top_p=1`, `--logprobs 0`, `--ignore-eos`, and target output lengths defined in the trace (`1K = 1,024`).
- Verify identical ordered input hashes between `align0000` and `align6645` before comparing durations.

All 10 measured batches recorded zero failed requests and exact target input/output token lengths. The reported time is client-side batch `duration` (prefill + decode) for one measured batch per configuration (no variance estimate).
