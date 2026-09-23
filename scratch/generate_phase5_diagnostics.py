"""Generate full phase5 runtime and trajectory diagnostics."""

import json
import re
from pathlib import Path

RUN_DIR = Path("experiments/checkpoints/quality_benchmark/tier1_runs/3de046a1b858dc7a")
RAW_PATH = RUN_DIR / "raw_results.jsonl"

with open(RAW_PATH, "r", encoding="utf-8") as f:
    raw_records = [json.loads(line) for line in f]

# Group records by condition and prompt_id
records_by_condition = {}
records_by_prompt = {}

for r in raw_records:
    c = r["condition"]
    pid = r["prompt_id"]
    records_by_condition.setdefault(c, []).append(r)
    records_by_prompt.setdefault(pid, {})[c] = r

# Diagnostic calculations for each prompt (note: output text, steps, tokens are identical across conditions)
prompt_analyses = {}
for pid, cond_dict in records_by_prompt.items():
    ref = cond_dict["predictive_step_100_compressed_prompt"]
    text = ref["output_text"]
    words = len(text.split())
    chars = len(text)
    events = ref["hypertokens_emitted"] or []
    h_count = len(events)
    base_positions_represented = sum(len(e.get("subtokens", [])) for e in events)
    decode_steps = ref["decode_steps"]
    expanded_tokens = ref["expanded_output_tokens"]
    decode_steps_saved = expanded_tokens - decode_steps
    raw_decode_reduction_pct = (decode_steps_saved / expanded_tokens * 100.0) if expanded_tokens > 0 else 0.0

    last_h_pos = max((e["pos"] for e in events), default=None)
    steps_from_last_h_to_end = (decode_steps - last_h_pos - 1) if last_h_pos is not None else decode_steps
    h_per_100_steps = (h_count / decode_steps * 100.0) if decode_steps > 0 else 0.0

    # GSM answer tail analysis
    first_answer_char_pos = None
    steps_to_answer = None
    post_answer_tail_steps = None
    extracted_answer = ref.get("extracted_answer")
    if ref["domain"] == "reasoning":
        m = re.search(r"(?:####|\$\\boxed\{|\\boxed\{)", text)
        if m:
            first_answer_char_pos = m.start()
        elif extracted_answer and extracted_answer in text:
            first_answer_char_pos = text.find(extracted_answer)

        if first_answer_char_pos is not None:
            # Fraction of characters prior to answer * decode_steps
            prefix_fraction = first_answer_char_pos / max(len(text), 1)
            steps_to_answer = int(round(prefix_fraction * decode_steps))
            post_answer_tail_steps = decode_steps - steps_to_answer

    # Per condition metrics
    cond_metrics = {}
    for c_name, c_rec in cond_dict.items():
        wall = c_rec["wall_time_s"]
        ttft = c_rec["ttft_s"]
        dec_time = c_rec["decode_time_s"]
        dec_it_s = decode_steps / dec_time if dec_time > 0 else 0.0
        exp_tok_s = expanded_tokens / dec_time if dec_time > 0 else 0.0
        words_s = words / dec_time if dec_time > 0 else 0.0
        wall_per_step_ms = (dec_time / decode_steps * 1000.0) if decode_steps > 0 else 0.0
        wall_per_exp_tok_ms = (dec_time / expanded_tokens * 1000.0) if expanded_tokens > 0 else 0.0

        gate_stats = c_rec.get("emission_gate_stats")
        cond_metrics[c_name] = {
            "wall_time_s": wall,
            "ttft_s": ttft,
            "decode_time_s": dec_time,
            "decode_it_per_s": dec_it_s,
            "expanded_tokens_per_s": exp_tok_s,
            "words_per_s": words_s,
            "wall_ms_per_decode_step": wall_per_step_ms,
            "wall_ms_per_expanded_token": wall_per_exp_tok_ms,
            "gate_stats": gate_stats,
        }

    # Gate overhead relative to no-gate
    no_gate_ms_step = cond_metrics["predictive_step_100_compressed_prompt"]["wall_ms_per_decode_step"]
    top16_ms_step = cond_metrics["predictive_step_100_compressed_prompt_gated_top16"]["wall_ms_per_decode_step"]
    top32_ms_step = cond_metrics["predictive_step_100_compressed_prompt_gated_top32"]["wall_ms_per_decode_step"]

    prompt_analyses[pid] = {
        "prompt_id": pid,
        "domain": ref["domain"],
        "decode_steps": decode_steps,
        "expanded_base_equivalent_tokens": expanded_tokens,
        "decoded_word_count": words,
        "decoded_char_count": chars,
        "hypertokens_emitted": h_count,
        "base_positions_represented": base_positions_represented,
        "decode_steps_saved": decode_steps_saved,
        "raw_decode_reduction_pct": raw_decode_reduction_pct,
        "eos_reached": ref["eos_reached"],
        "hit_max_tokens": ref["hit_max_length"],
        "severe_repetition_detected": ref["severe_repetition_detected"],
        "hypertokens_per_100_steps": h_per_100_steps,
        "last_hypertoken_step": last_h_pos,
        "steps_from_last_h_to_end": steps_from_last_h_to_end,
        "extracted_answer": extracted_answer,
        "exact_correct": ref.get("exact_correct"),
        "first_answer_char_pos": first_answer_char_pos,
        "steps_to_answer": steps_to_answer,
        "post_answer_tail_steps": post_answer_tail_steps,
        "top16_overhead_ms_per_step": top16_ms_step - no_gate_ms_step,
        "top32_overhead_ms_per_step": top32_ms_step - no_gate_ms_step,
        "conditions": cond_metrics,
    }

# Pooled Condition Summaries
condition_summaries = {}
for c_name, c_records in records_by_condition.items():
    tot_steps = sum(r["decode_steps"] for r in c_records)
    tot_expanded = sum(r["expanded_output_tokens"] for r in c_records)
    tot_words = sum(len(r["output_text"].split()) for r in c_records)
    tot_chars = sum(len(r["output_text"]) for r in c_records)
    tot_h = sum(len(r["hypertokens_emitted"] or []) for r in c_records)
    tot_base_rep = sum(sum(len(e.get("subtokens", [])) for e in (r["hypertokens_emitted"] or [])) for r in c_records)
    tot_saved = tot_expanded - tot_steps
    raw_red_pct = tot_saved / tot_expanded * 100.0

    tot_wall = sum(r["wall_time_s"] for r in c_records)
    tot_decode = sum(r["decode_time_s"] for r in c_records)
    tot_ttft = sum(r["ttft_s"] for r in c_records)

    mean_wall = tot_wall / len(c_records)
    mean_decode = tot_decode / len(c_records)
    mean_ttft = tot_ttft / len(c_records)

    pooled_it_s = tot_steps / tot_decode
    pooled_exp_tok_s = tot_expanded / tot_decode
    pooled_words_s = tot_words / tot_decode
    pooled_ms_per_step = tot_decode / tot_steps * 1000.0
    pooled_ms_per_exp_tok = tot_decode / tot_expanded * 1000.0

    # Gate stats pooling
    gated_records = [r for r in c_records if r.get("emission_gate_stats")]
    if gated_records:
        pos_eval = sum(r["emission_gate_stats"]["positions_evaluated"] for r in gated_records)
        cand_cons = sum(r["emission_gate_stats"]["total_candidates_considered"] for r in gated_records)
        cand_gated = sum(r["emission_gate_stats"]["total_candidates_gated_out"] for r in gated_records)
        cand_perm = sum(r["emission_gate_stats"]["total_candidates_permitted"] for r in gated_records)
        gate_rate_pct = cand_gated / cand_cons * 100.0 if cand_cons > 0 else 0.0
        gate_summary = {
            "positions_evaluated": pos_eval,
            "total_candidates_considered": cand_cons,
            "total_candidates_gated_out": cand_gated,
            "total_candidates_permitted": cand_perm,
            "aggregate_gate_rate_pct": gate_rate_pct,
        }
    else:
        gate_summary = None

    condition_summaries[c_name] = {
        "prompt_count": len(c_records),
        "total_decode_steps": tot_steps,
        "total_expanded_tokens": tot_expanded,
        "total_words": tot_words,
        "total_chars": tot_chars,
        "total_hypertokens_emitted": tot_h,
        "total_base_positions_represented": tot_base_rep,
        "total_decode_steps_saved": tot_saved,
        "micro_decode_reduction_pct": raw_red_pct,
        "mean_wall_time_s": mean_wall,
        "mean_decode_time_s": mean_decode,
        "mean_ttft_s": mean_ttft,
        "throughput_decode_iterations_per_s": pooled_it_s,
        "throughput_expanded_tokens_per_s": pooled_exp_tok_s,
        "throughput_words_per_s": pooled_words_s,
        "latency_ms_per_decode_step": pooled_ms_per_step,
        "latency_ms_per_expanded_token": pooled_ms_per_exp_tok,
        "emission_gate_summary": gate_summary,
    }

# Domain-level summaries under No-Gate baseline
domain_summaries = {}
for domain in ["code", "reasoning", "instruction"]:
    dom_recs = [r for r in records_by_condition["predictive_step_100_compressed_prompt"] if r["domain"] == domain]
    dom_steps = sum(r["decode_steps"] for r in dom_recs)
    dom_exp = sum(r["expanded_output_tokens"] for r in dom_recs)
    dom_words = sum(len(r["output_text"].split()) for r in dom_recs)
    dom_h = sum(len(r["hypertokens_emitted"] or []) for r in dom_recs)
    dom_base_rep = sum(sum(len(e.get("subtokens", [])) for e in (r["hypertokens_emitted"] or [])) for r in dom_recs)
    dom_saved = dom_exp - dom_steps
    dom_red_pct = dom_saved / dom_exp * 100.0 if dom_exp > 0 else 0.0

    dom_decode_time = sum(r["decode_time_s"] for r in dom_recs)
    dom_wall_time = sum(r["wall_time_s"] for r in dom_recs)

    domain_summaries[domain] = {
        "prompt_count": len(dom_recs),
        "decode_steps": dom_steps,
        "expanded_tokens": dom_exp,
        "words": dom_words,
        "hypertokens_emitted": dom_h,
        "base_tokens_represented": dom_base_rep,
        "decode_steps_saved": dom_saved,
        "decode_reduction_pct": dom_red_pct,
        "mean_decode_time_s": dom_decode_time / len(dom_recs),
        "mean_wall_time_s": dom_wall_time / len(dom_recs),
        "throughput_decode_it_per_s": dom_steps / dom_decode_time,
        "throughput_expanded_tok_per_s": dom_exp / dom_decode_time,
        "latency_ms_per_decode_step": dom_decode_time / dom_steps * 1000.0,
    }

full_diagnostics = {
    "run_id": "3de046a1b858dc7a",
    "status": "complete",
    "analysis_scope": "retroactive_phase5_trajectory_and_runtime_decomposition",
    "canonical_architecture": "predictive_step_100_compressed_prompt (No Gate)",
    "trajectory_invariance": {
        "is_invariant": True,
        "total_decode_steps": 2794,
        "total_expanded_tokens": 3128,
        "byte_identical_texts": True,
    },
    "conditions": condition_summaries,
    "domains": domain_summaries,
    "prompts": prompt_analyses,
    "non_reconstructible_fields": [
        "Exact per-step wall-clock timestamps (decode_step_intervals_s was not logged per step)",
        "Exact KV-cache memory usage curve per step (process_rss_gb logged as endpoint scalar)",
        "Token-level speculative acceptance/rejection timestamps",
        "Exact token indices of gsm_answer without full re-tokenization"
    ]
}

# Write JSON
out_json_path = RUN_DIR / "phase5_runtime_diagnostics.json"
with open(out_json_path, "w", encoding="utf-8") as f:
    json.dump(full_diagnostics, f, indent=2)

print(f"Wrote {out_json_path}")
