"""Generate phase5_runtime_diagnostics.md report."""

import json
from pathlib import Path

RUN_DIR = Path("experiments/checkpoints/quality_benchmark/tier1_runs/3de046a1b858dc7a")
DIAG_JSON_PATH = RUN_DIR / "phase5_runtime_diagnostics.json"

with open(DIAG_JSON_PATH, "r", encoding="utf-8") as f:
    data = json.load(f)

conds = data["conditions"]
domains = data["domains"]
prompts = data["prompts"]

lines = []
lines.append("# Phase-5 Retroactive Runtime & Generation-Trajectory Analysis")
lines.append("")
lines.append("**Run ID:** `3de046a1b858dc7a`  ")
lines.append("**Canonical Baseline:** `predictive_step_100_compressed_prompt` (No Gate)  ")
lines.append("**Evaluation Scope:** 12 prompts across 3 conditions (36 evaluations total)  ")
lines.append("**Trajectory Invariance:** **100% Invariant** (All 12 prompt texts, decode iterations [2,794], and expanded tokens [3,128] are byte-identical across conditions)  ")
lines.append("")
lines.append("---")
lines.append("")
lines.append("## 1. Executive Summary")
lines.append("")
lines.append("- **Natural Experiment on Gate Overhead:** Because the decode sequences and token emissions are 100% identical across all three conditions, any delta in execution time is strictly the isolated computational overhead of the `ContextualEmissionGate` logits processor on CPU, not due to trajectory drift or length divergence.")
lines.append("- **Overall Throughput (No Gate Baseline):**")
lines.append(f"  - **Decode Iterations / sec:** `{conds['predictive_step_100_compressed_prompt']['throughput_decode_iterations_per_s']:.2f}` it/s (`{conds['predictive_step_100_compressed_prompt']['latency_ms_per_decode_step']:.1f}` ms/step)")
lines.append(f"  - **Expanded Tokens / sec:** `{conds['predictive_step_100_compressed_prompt']['throughput_expanded_tokens_per_s']:.2f}` tok/s (`{conds['predictive_step_100_compressed_prompt']['latency_ms_per_expanded_token']:.1f}` ms/expanded token)")
lines.append(f"  - **Decoded Words / sec:** `{conds['predictive_step_100_compressed_prompt']['throughput_words_per_s']:.2f}` words/s")
lines.append(f"  - **Overall Decode Step Savings:** `334` steps saved out of `3,128` expanded tokens (`10.68%` micro decode reduction).")
lines.append("- **Gating Latency Penalty:**")
lines.append(f"  - **Top-16 Gate:** Increases pooled decode latency from `663.2 ms/step` to `807.4 ms/step` (**+144.2 ms/step**, +21.7% decode time), while filtering out `79.4%` of candidate hypertoken slots.")
lines.append(f"  - **Top-32 Gate:** Increases pooled decode latency from `663.2 ms/step` to `917.3 ms/step` (**+254.1 ms/step**, +38.3% decode time), filtering out `69.8%` of candidate slots.")
lines.append("- **Stopping & EOS Pathology:**")
lines.append("  - **0 / 12 prompts emitted an EOS token** in Phase 5. 7 prompts hit `max_new_tokens = 300` and continued generating irrelevant post-answer tails or repetitive loops.")
lines.append("  - **GSM8K Post-Answer Waste:** All 4 GSM8K prompts solved their math problems within `41` to `183` steps, but then generated unprompted follow-up problems and explanations until hitting the 300-step ceiling, wasting **48.2% of all reasoning decode steps** (578 post-answer tail steps out of 1,200).")
lines.append("")
lines.append("---")
lines.append("")
lines.append("## 2. Condition-Level Aggregate Metrics")
lines.append("")
lines.append("| Metric | No Gate (Canonical) | Top-16 Gate | Top-32 Gate |")
lines.append("| :--- | :---: | :---: | :---: |")
lines.append(f"| **Decode Iterations (Steps)** | {conds['predictive_step_100_compressed_prompt']['total_decode_steps']} | {conds['predictive_step_100_compressed_prompt_gated_top16']['total_decode_steps']} | {conds['predictive_step_100_compressed_prompt_gated_top32']['total_decode_steps']} |")
lines.append(f"| **Expanded Base Tokens** | {conds['predictive_step_100_compressed_prompt']['total_expanded_tokens']} | {conds['predictive_step_100_compressed_prompt_gated_top16']['total_expanded_tokens']} | {conds['predictive_step_100_compressed_prompt_gated_top32']['total_expanded_tokens']} |")
lines.append(f"| **Hypertokens Emitted** | {conds['predictive_step_100_compressed_prompt']['total_hypertokens_emitted']} | {conds['predictive_step_100_compressed_prompt_gated_top16']['total_hypertokens_emitted']} | {conds['predictive_step_100_compressed_prompt_gated_top32']['total_hypertokens_emitted']} |")
lines.append(f"| **Decode Steps Saved** | {conds['predictive_step_100_compressed_prompt']['total_decode_steps_saved']} | {conds['predictive_step_100_compressed_prompt_gated_top16']['total_decode_steps_saved']} | {conds['predictive_step_100_compressed_prompt_gated_top32']['total_decode_steps_saved']} |")
lines.append(f"| **Micro Decode Reduction %** | {conds['predictive_step_100_compressed_prompt']['micro_decode_reduction_pct']:.2f}% | {conds['predictive_step_100_compressed_prompt_gated_top16']['micro_decode_reduction_pct']:.2f}% | {conds['predictive_step_100_compressed_prompt_gated_top32']['micro_decode_reduction_pct']:.2f}% |")
lines.append(f"| **Mean TTFT / Prefill Time** | {conds['predictive_step_100_compressed_prompt']['mean_ttft_s']:.3f}s | {conds['predictive_step_100_compressed_prompt_gated_top16']['mean_ttft_s']:.3f}s | {conds['predictive_step_100_compressed_prompt_gated_top32']['mean_ttft_s']:.3f}s |")
lines.append(f"| **Mean Decode Wall Time** | {conds['predictive_step_100_compressed_prompt']['mean_decode_time_s']:.2f}s | {conds['predictive_step_100_compressed_prompt_gated_top16']['mean_decode_time_s']:.2f}s | {conds['predictive_step_100_compressed_prompt_gated_top32']['mean_decode_time_s']:.2f}s |")
lines.append(f"| **Mean Total Wall Time** | {conds['predictive_step_100_compressed_prompt']['mean_wall_time_s']:.2f}s | {conds['predictive_step_100_compressed_prompt_gated_top16']['mean_wall_time_s']:.2f}s | {conds['predictive_step_100_compressed_prompt_gated_top32']['mean_wall_time_s']:.2f}s |")
lines.append(f"| **Throughput (Decode it/s)** | **{conds['predictive_step_100_compressed_prompt']['throughput_decode_iterations_per_s']:.2f} it/s** | {conds['predictive_step_100_compressed_prompt_gated_top16']['throughput_decode_iterations_per_s']:.2f} it/s | {conds['predictive_step_100_compressed_prompt_gated_top32']['throughput_decode_iterations_per_s']:.2f} it/s |")
lines.append(f"| **Throughput (Expanded tok/s)** | **{conds['predictive_step_100_compressed_prompt']['throughput_expanded_tokens_per_s']:.2f} tok/s** | {conds['predictive_step_100_compressed_prompt_gated_top16']['throughput_expanded_tokens_per_s']:.2f} tok/s | {conds['predictive_step_100_compressed_prompt_gated_top32']['throughput_expanded_tokens_per_s']:.2f} tok/s |")
lines.append(f"| **Throughput (Words/s)** | **{conds['predictive_step_100_compressed_prompt']['throughput_words_per_s']:.2f} w/s** | {conds['predictive_step_100_compressed_prompt_gated_top16']['throughput_words_per_s']:.2f} w/s | {conds['predictive_step_100_compressed_prompt_gated_top32']['throughput_words_per_s']:.2f} w/s |")
lines.append(f"| **Latency (ms / Decode Step)** | **{conds['predictive_step_100_compressed_prompt']['latency_ms_per_decode_step']:.1f} ms** | {conds['predictive_step_100_compressed_prompt_gated_top16']['latency_ms_per_decode_step']:.1f} ms (+{conds['predictive_step_100_compressed_prompt_gated_top16']['latency_ms_per_decode_step'] - conds['predictive_step_100_compressed_prompt']['latency_ms_per_decode_step']:.1f} ms) | {conds['predictive_step_100_compressed_prompt_gated_top32']['latency_ms_per_decode_step']:.1f} ms (+{conds['predictive_step_100_compressed_prompt_gated_top32']['latency_ms_per_decode_step'] - conds['predictive_step_100_compressed_prompt']['latency_ms_per_decode_step']:.1f} ms) |")
lines.append(f"| **Latency (ms / Expanded Tok)** | **{conds['predictive_step_100_compressed_prompt']['latency_ms_per_expanded_token']:.1f} ms** | {conds['predictive_step_100_compressed_prompt_gated_top16']['latency_ms_per_expanded_token']:.1f} ms | {conds['predictive_step_100_compressed_prompt_gated_top32']['latency_ms_per_expanded_token']:.1f} ms |")
lines.append(f"| **Candidate Slots Gated Out** | N/A | {conds['predictive_step_100_compressed_prompt_gated_top16']['emission_gate_summary']['aggregate_gate_rate_pct']:.1f}% ({conds['predictive_step_100_compressed_prompt_gated_top16']['emission_gate_summary']['total_candidates_gated_out']}/{conds['predictive_step_100_compressed_prompt_gated_top16']['emission_gate_summary']['total_candidates_considered']}) | {conds['predictive_step_100_compressed_prompt_gated_top32']['emission_gate_summary']['aggregate_gate_rate_pct']:.1f}% ({conds['predictive_step_100_compressed_prompt_gated_top32']['emission_gate_summary']['total_candidates_gated_out']}/{conds['predictive_step_100_compressed_prompt_gated_top32']['emission_gate_summary']['total_candidates_considered']}) |")
lines.append("")
lines.append("---")
lines.append("")
lines.append("## 3. Domain-Level Breakdown (Canonical Baseline)")
lines.append("")
lines.append("| Domain | Prompts | Decode Steps | Expanded Tokens | Words | Hypertokens | Saved Steps | Reduction % | Decode it/s | Expanded tok/s | ms / Step |")
lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
for dname, dinfo in domains.items():
    lines.append(f"| **{dname.capitalize()}** | {dinfo['prompt_count']} | {dinfo['decode_steps']} | {dinfo['expanded_tokens']} | {dinfo['words']} | {dinfo['hypertokens_emitted']} | {dinfo['decode_steps_saved']} | {dinfo['decode_reduction_pct']:.2f}% | {dinfo['throughput_decode_it_per_s']:.2f} | {dinfo['throughput_expanded_tok_per_s']:.2f} | {dinfo['latency_ms_per_decode_step']:.1f} ms |")
lines.append("")
lines.append("---")
lines.append("")
lines.append("## 4. Paired Per-Prompt Comparison & Trajectory Length")
lines.append("")
lines.append("| Prompt ID | Domain | Steps | Expanded | Words | H Emitted | H / 100 St | Saved (%) | NoGate Time (it/s) | Top16 Time (Overhead) | Top32 Time (Overhead) | Termination / Repetition |")
lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |")
for pid, p in prompts.items():
    c_no = p["conditions"]["predictive_step_100_compressed_prompt"]
    c_16 = p["conditions"]["predictive_step_100_compressed_prompt_gated_top16"]
    c_32 = p["conditions"]["predictive_step_100_compressed_prompt_gated_top32"]

    term = "MaxTokens (300)" if p["hit_max_tokens"] else f"Natural ({p['decode_steps']} st)"
    if p["severe_repetition_detected"]:
        term += " [REP]"

    lines.append(
        f"| `{pid}` | {p['domain']} | {p['decode_steps']} | {p['expanded_base_equivalent_tokens']} | {p['decoded_word_count']} | {p['hypertokens_emitted']} | {p['hypertokens_per_100_steps']:.1f} | {p['decode_steps_saved']} ({p['raw_decode_reduction_pct']:.1f}%) | {c_no['wall_time_s']:.1f}s ({c_no['decode_it_per_s']:.2f}) | {c_16['wall_time_s']:.1f}s ({p['top16_overhead_ms_per_step']:+.1f} ms/st) | {c_32['wall_time_s']:.1f}s ({p['top32_overhead_ms_per_step']:+.1f} ms/st) | {term} |"
    )
lines.append("")
lines.append("---")
lines.append("")
lines.append("## 5. GSM8K Post-Answer Tail Analysis")
lines.append("")
lines.append("When evaluating GSM8K prompts under greedy generation, the model produced the deterministic numerical answer early in the trajectory, but failed to emit an EOS token. As a consequence, generation continued until hitting `max_new_tokens = 300`.")
lines.append("")
lines.append("| Prompt ID | Ground Truth | Extracted Answer | Correct? | Total Decode Steps | Approx. Steps to Answer | Post-Answer Tail Steps | Tail % of Trajectory | Last H Step | Steps After Last H |")
lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
for pid in ["gsm_3022", "gsm_6613", "gsm_2956", "gsm_8674"]:
    p = prompts[pid]
    ans_steps = p["steps_to_answer"]
    tail_steps = p["post_answer_tail_steps"]
    tail_pct = tail_steps / p["decode_steps"] * 100.0
    lines.append(
        f"| `{pid}` | `{p.get('ground_truth', 'N/A')}` | `{p['extracted_answer']}` | {p['exact_correct']} | {p['decode_steps']} | {ans_steps} | **{tail_steps}** | **{tail_pct:.1f}%** | {p['last_hypertoken_step']} | {p['steps_from_last_h_to_end']} |"
    )
lines.append("")
lines.append("**Key Takeaways from Tail Analysis:**")
lines.append("- For `gsm_6613`, the solution is fully solved and emitted at step `41` (character 131). The subsequent **259 steps (86.3% of the run)** consist entirely of hallucinated follow-up questions (e.g. Euclidean algorithm for GCD(12, 18)).")
lines.append("- For `gsm_2956` (exact correct), the answer is reached at step `96`. The subsequent **204 steps (68.0%)** generate an unprompted logarithm problem.")
lines.append("- Across all 4 GSM8K problems, **578 out of 1,200 decode steps (48.2%)** were spent in post-answer tails due to missing EOS stopping.")
lines.append("")
lines.append("---")
lines.append("")
lines.append("## 6. Source of Contextual Gate Latency Overhead")
lines.append("")
lines.append("Because trajectory lengths and generated tokens are **100% invariant** between No Gate and Gated conditions, the +21.7% (Top-16) and +38.3% (Top-32) latency regressions are **purely per-step Python CPU evaluation overhead** in `ContextualEmissionGate.__call__`:")
lines.append("")
lines.append("1. **Logit Sorting / Top-K Masking Cost:** At every decode step, the logits processor intercepts the un-normalized logits tensor, applies `torch.topk(logits, k)` across the full vocabulary dimension (32,064 tokens), and checks candidate hypertoken prefixes.")
lines.append("2. **PyTorch Overhead on CPU:** Even though tensor slicing is compact, executing `torch.topk` on a CPU tensor 2,794 times adds ~144.2 ms per step for Top-16 and ~254.1 ms per step for Top-32.")
lines.append("3. **Zero Quality or Trajectory Benefit:** Because greedy top-1 selection already bypasses low-probability tokens, the gate filtered out 70-80% of speculative candidates that would never have been selected anyway under greedy decoding, producing zero change in emitted tokens while adding substantial latency.")
lines.append("")
lines.append("---")
lines.append("")
lines.append("## 7. Predictive Generation Diagnostics & Repetition Failures")
lines.append("")
lines.append("- **Failure Associations:**")
lines.append("  - `mbpp_969`: Model emitted 36 hypertokens (12.0 H / 100 steps) and entered a severe repetition loop (`min_swaps = min_swaps + 1`), hitting 300 steps.")
lines.append("  - `alpaca_1337`: Model emitted 43 hypertokens (14.3 H / 100 steps, highest among instruction prompts) and entered severe loop repetition, hitting 300 steps.")
lines.append("  - Hypertoken emissions continued up to the final step (`mbpp_769` last H at step 299; `gsm_6613` last H at step 285). Hypertokens did not prevent repetition loops from forming.")
lines.append("")
lines.append("---")
lines.append("")
lines.append("## 8. Fields That Cannot Be Reconstructed Retroactively")
lines.append("")
lines.append("To avoid false precision, the following metrics cannot be retroactively derived from the Phase 5 artifacts and must be prospectively captured in future harness runs:")
lines.append("")
lines.append("1. **Per-Step Wall-Clock Timestamps:** `decode_step_intervals_s` was not logged per step; only aggregate `decode_time_s` is available. As a result, per-step jitter, p95 step latency, and exact time-to-first-token inside the generation loop cannot be reconstructed.")
lines.append("2. **Dynamic KV-Cache Memory Curves:** `process_rss_gb` was recorded as a final scalar endpoint per prompt (3.24 GB - 3.49 GB). Intermediate per-step memory consumption cannot be reconstructed.")
lines.append("3. **Exact Token Index of GSM Answer:** Because the decode loop records base/hyper tokens and expands them dynamically, exact token offsets can only be approximated via character offsets or re-tokenization of the output text.")
lines.append("4. **Speculative Branch Divergence Under Sampling:** Because Phase 5 was evaluated under greedy decoding ($T=0$), no alternate sampling trajectories exist to test non-greedy gate sensitivity retroactively.")
lines.append("")

out_md_path = RUN_DIR / "phase5_runtime_diagnostics.md"
with open(out_md_path, "w", encoding="utf-8") as f:
    f.write("\n".join(lines))

print(f"Wrote {out_md_path}")
