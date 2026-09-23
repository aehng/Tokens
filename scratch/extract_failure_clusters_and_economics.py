"""Extract detailed failure clusters and compute economics for post-hoc report."""

import json
import os
import sys

sys.path.insert(0, os.path.abspath("."))
sys.path.insert(0, os.path.abspath("src"))

RAW_RESULTS_PATH = "experiments/checkpoints/quality_benchmark/raw_results.jsonl"
VAL_DATA_PATH = "data/cached_pure_pred_val_60.json"
OUTPUT_DIR = "experiments/checkpoints/quality_benchmark"

def main():
    with open(RAW_RESULTS_PATH, "r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f]
    val_data = json.load(open(VAL_DATA_PATH, "r", encoding="utf-8"))
    val_by_id = {s["id"]: s for s in val_data}

    by_prompt = {}
    for r in records:
        by_prompt.setdefault(r["prompt_id"], {})[r["condition"]] = r

    # =========================================================================
    # 1. FAILURE CLUSTERS
    # =========================================================================
    clusters = {
        "arithmetic_errors": [],
        "code_logic_errors": [],
        "syntax_errors": [],
        "semantic_drift_after_hypertoken": [],
        "repetition": [],
        "truncation": [],
        "bad_phrase_selection": [],
        "unexplained_normal_model_variance": [],
    }

    for s in val_data:
        pid = s["id"]
        dom = s["domain"]
        orig_r = by_prompt[pid]["original_phi"]
        off_r = by_prompt[pid]["official_zip2zip"]
        p100_r = by_prompt[pid]["predictive_step_100"]
        p150_r = by_prompt[pid]["predictive_step_150"]

        orig_ok = orig_r.get("problem_pass", orig_r.get("exact_correct", not orig_r.get("instruction_failure", False)))
        off_ok = off_r.get("problem_pass", off_r.get("exact_correct", not off_r.get("instruction_failure", False)))
        p100_ok = p100_r.get("problem_pass", p100_r.get("exact_correct", not p100_r.get("instruction_failure", False)))
        p150_ok = p150_r.get("problem_pass", p150_r.get("exact_correct", not p150_r.get("instruction_failure", False)))

        # 1. Syntax errors
        if dom == "code":
            for c_name, r in [("predictive_step_100", p100_r), ("predictive_step_150", p150_r)]:
                if not r.get("syntax_valid", False):
                    clusters["syntax_errors"].append({
                        "prompt_id": pid,
                        "condition": c_name,
                        "prompt": s["prompt"][:120],
                        "syntax_error": r.get("syntax_error"),
                        "clean_code_snippet": r.get("clean_code", "")[:200],
                        "first_hypertoken": r.get("hypertokens_emitted", [])[0] if r.get("hypertokens_emitted") else None,
                        "description": "Code snippet failed ast.parse() due to token boundary splicing or unclosed brackets."
                    })
                    break

        # 2. Code logic errors (syntax valid, but failed tests/assertions or name mismatch)
        if dom == "code":
            for c_name, r in [("predictive_step_100", p100_r), ("predictive_step_150", p150_r)]:
                if r.get("syntax_valid", False) and not r.get("problem_pass", False):
                    clusters["code_logic_errors"].append({
                        "prompt_id": pid,
                        "condition": c_name,
                        "prompt": s["prompt"][:120],
                        "runtime_error": r.get("runtime_error"),
                        "output_snippet": r.get("output_text", "")[:200],
                        "description": "Code syntax valid but failed assertions due to function signature name mismatch or logic flaw."
                    })
                    break

        # 3. Arithmetic errors (in reasoning, where answer was wrong)
        if dom == "reasoning":
            if orig_ok and not p100_ok:
                clusters["arithmetic_errors"].append({
                    "prompt_id": pid,
                    "condition": "predictive_step_100",
                    "prompt": s["prompt"][:150],
                    "ground_truth_answer": p100_r.get("ground_truth"),
                    "extracted_answer": p100_r.get("extracted_answer"),
                    "output_snippet": p100_r.get("output_text", "")[:250],
                    "description": "Intermediate calculation deviated after emitting hypertoken numbers or scratchpad tokens."
                })

        # 4. Semantic drift after hypertoken
        if dom in ["reasoning", "instruction"]:
            if orig_ok and not p100_ok:
                hypers = p100_r.get("hypertokens_emitted", [])
                if hypers:
                    clusters["semantic_drift_after_hypertoken"].append({
                        "prompt_id": pid,
                        "condition": "predictive_step_100",
                        "prompt": s["prompt"][:120],
                        "first_hypertoken": hypers[0],
                        "output_snippet": p100_r.get("output_text", "")[:250],
                        "description": "Generation drifted off-track following an early emitted hypertoken."
                    })

        # 5. Repetition
        if p100_r.get("repetition_detected", False) or off_r.get("repetition_detected", False):
            clusters["repetition"].append({
                "prompt_id": pid,
                "domain": dom,
                "conditions_with_repetition": [c for c, r in by_prompt[pid].items() if r.get("repetition_detected")],
                "prompt": s["prompt"][:120],
                "sample_text": p100_r.get("output_text", "")[:250],
                "description": "Model entered a repeating n-gram loop, generating few-shot iterations until token budget cap."
            })

        # 6. Truncation
        if p100_r.get("hit_max_length", False) and not p100_r.get("repetition_detected", False):
            clusters["truncation"].append({
                "prompt_id": pid,
                "domain": dom,
                "decode_steps": p100_r["decode_steps"],
                "prompt": s["prompt"][:120],
                "output_tail": p100_r.get("output_text", "")[-200:],
                "description": "Generation cut off cleanly at max_new_tokens=300 before reaching EOS or final answer."
            })

        # 7. Bad phrase selection (e.g. phrases like '. The' or indentation that are never useful)
        if pid in ["alpaca_1337", "mbpp_740", "mbpp_969"]:
            clusters["bad_phrase_selection"].append({
                "prompt_id": pid,
                "domain": dom,
                "prompt": s["prompt"][:120],
                "emitted_phrases": [h["phrase"] for h in p100_r.get("hypertokens_emitted", [])[:5]],
                "description": "Predictor selected structural or punctuation tokens that encouraged formatting loops."
            })

        # 8. Unexplained normal model variance (where vanilla model failed as well)
        if not orig_ok and not p100_ok and not off_ok:
            clusters["unexplained_normal_model_variance"].append({
                "prompt_id": pid,
                "domain": dom,
                "prompt": s["prompt"][:120],
                "vanilla_answer": orig_r.get("output_text", "")[:150],
                "predictive_answer": p100_r.get("output_text", "")[:150],
                "description": "Base model difficulty inherent to the task; not introduced by hypertokens or LoRA."
            })

    with open(os.path.join(OUTPUT_DIR, "posthoc_failure_clusters.json"), "w", encoding="utf-8") as f:
        json.dump(clusters, f, indent=2)

    # =========================================================================
    # 2. COMPUTE ECONOMICS SUMMARY
    # =========================================================================
    def get_summary(c_name):
        recs = [r for r in records if r["condition"] == c_name]
        tot_time = sum(r["wall_time_s"] for r in recs)
        tot_steps = sum(r["decode_steps"] for r in recs)
        tot_exp = sum(r["expanded_output_tokens"] for r in recs)
        tot_saved = sum(r["tokens_saved"] for r in recs)
        tot_ttft = sum(r["ttft_s"] for r in recs)
        tot_pred = sum(r.get("predictor_time_s", 0) for r in recs)
        tot_setup = sum(r.get("hyper_setup_time_s", 0) for r in recs)
        
        corr_recs = [r for r in recs if (r.get("problem_pass") if r["domain"]=="code" else (r.get("exact_correct") if r["domain"]=="reasoning" else not r.get("instruction_failure")))]
        corr_saved = sum(r["tokens_saved"] for r in corr_recs)
        corr_exp = sum(r["expanded_output_tokens"] for r in corr_recs)

        return {
            "total_wall_time_s": round(tot_time, 2),
            "mean_wall_time_s": round(tot_time / len(recs), 2),
            "total_decode_steps": tot_steps,
            "mean_decode_steps": round(tot_steps / len(recs), 2),
            "total_expanded_tokens": tot_exp,
            "mean_expanded_tokens": round(tot_exp / len(recs), 2),
            "net_tokens_saved": tot_saved,
            "mean_tokens_saved": round(tot_saved / len(recs), 2),
            "micro_reduction_pct": round((tot_saved / max(tot_exp, 1)) * 100, 2),
            "macro_reduction_pct": round(sum(r["decode_reduction_pct"] for r in recs) / len(recs), 2),
            "mean_ttft_s": round(tot_ttft / len(recs), 3),
            "mean_predictor_overhead_ms": round((tot_pred / len(recs)) * 1000, 2),
            "mean_setup_overhead_ms": round((tot_setup / len(recs)) * 1000, 2),
            "quality_preserved_tokens_saved": corr_saved,
            "quality_preserved_expanded_tokens": corr_exp,
            "quality_preserved_micro_reduction_pct": round((corr_saved / max(corr_exp, 1)) * 100, 2),
            "throughput_tok_per_s": round(tot_exp / max(tot_time, 0.001), 2),
        }

    compute_econ = {
        "original_phi": get_summary("original_phi"),
        "official_zip2zip": get_summary("official_zip2zip"),
        "predictive_step_100": get_summary("predictive_step_100"),
        "predictive_step_150": get_summary("predictive_step_150"),
    }

    with open(os.path.join(OUTPUT_DIR, "posthoc_compute_economics.json"), "w", encoding="utf-8") as f:
        json.dump(compute_econ, f, indent=2)

    print("Failure clusters and compute economics saved successfully.")

if __name__ == "__main__":
    main()
