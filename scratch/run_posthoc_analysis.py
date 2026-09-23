"""Comprehensive offline post-hoc analysis of the 60-prompt quality benchmark."""

import json
import math
import os
import pickle
import re
import sys
from typing import Any, Dict, List, Optional, Set, Tuple
from collections import Counter, defaultdict

sys.path.insert(0, os.path.abspath("."))
sys.path.insert(0, os.path.abspath("src"))

from transformers import AutoTokenizer
from zip2zip.predictor_policy import CappedPredictorPolicy

RAW_RESULTS_PATH = "experiments/checkpoints/quality_benchmark/raw_results.jsonl"
VAL_DATA_PATH = "data/cached_pure_pred_val_60.json"
PREDICTOR_PATH = "experiments/checkpoints/cached_predictor.pkl"
OUTPUT_DIR = "experiments/checkpoints/quality_benchmark"

def categorize_phrase(phrase: str) -> str:
    """Categorize a hypertoken phrase."""
    # Check numeric first
    if any(c.isdigit() for c in phrase):
        return "numeric"
    # Check code keywords / syntax
    code_patterns = ["def ", "return ", "assert", "import", "for ", "in range", "len(", "()", "[]", "print(", "]:", "):\n", "]:\n", "\nassert", " == "]
    if any(p in phrase for p in code_patterns):
        return "code"
    # Check common English function / connective phrases
    common_patterns = ["of the", "in the", "to be", "and the", "it is", "that is", "as a", "for the", "with the", "on the", "by the", "from the", "to the", "at the", "is a", "can be", "will be", "Input:", "Answer:", "Output:"]
    if any(p.lower() in phrase.lower() for p in common_patterns):
        return "function/common phrase"
    # Pure letters / words
    clean = phrase.strip()
    if clean.isalpha() or (clean.replace(" ", "").isalpha() and " " in clean):
        return "semantic/content"
    # Punctuation / structural
    if all(not c.isalnum() for c in clean):
        return "code" if any(c in "{}[]():=><" for c in clean) else "other"
    return "other"


def main():
    with open(RAW_RESULTS_PATH, "r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f]

    val_data = json.load(open(VAL_DATA_PATH, "r", encoding="utf-8"))
    val_by_id = {s["id"]: s for s in val_data}

    # Group by prompt_id and condition
    by_prompt: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
    for r in records:
        by_prompt[r["prompt_id"]][r["condition"]] = r

    conditions = ["original_phi", "official_zip2zip", "predictive_step_100", "predictive_step_150"]
    domains = ["code", "reasoning", "instruction"]

    def is_correct(r: Dict[str, Any]) -> bool:
        dom = r["domain"]
        if dom == "code":
            return r.get("problem_pass", False)
        elif dom == "reasoning":
            return r.get("exact_correct", False)
        elif dom == "instruction":
            return not r.get("instruction_failure", False)
        return False

    print(f"Loaded {len(records)} records across {len(by_prompt)} prompts.")

    # =========================================================================
    # 1. QUALITY VS COMPRESSION
    # =========================================================================
    q_vs_comp = {}
    for c in ["official_zip2zip", "predictive_step_100", "predictive_step_150"]:
        c_recs = [r for r in records if r["condition"] == c]
        
        # Preserved vs Regressed prompts (relative to Original Phi)
        # Quality Preserved: where model is correct
        # Quality Regressed: where original was correct but candidate was wrong
        # All failed: where model is wrong
        
        correct_recs = [r for r in c_recs if is_correct(r)]
        failed_recs = [r for r in c_recs if not is_correct(r)]
        
        regressed_recs = []
        for r in c_recs:
            pid = r["prompt_id"]
            orig_r = by_prompt[pid].get("original_phi")
            if orig_r and is_correct(orig_r) and not is_correct(r):
                regressed_recs.append(r)

        def calc_compression(recs):
            if not recs:
                return {"decode_steps": 0, "expanded_tokens": 0, "tokens_saved": 0, "reduction_pct": 0.0, "mean_hypers": 0.0}
            tot_steps = sum(r["decode_steps"] for r in recs)
            tot_exp = sum(r["expanded_output_tokens"] for r in recs)
            tot_saved = sum(r["tokens_saved"] for r in recs)
            mean_hypers = sum(r["hypertokens_count"] for r in recs) / len(recs)
            pct = round((tot_saved / max(tot_exp, 1)) * 100, 2)
            return {
                "count": len(recs),
                "decode_steps": tot_steps,
                "expanded_tokens": tot_exp,
                "tokens_saved": tot_saved,
                "reduction_pct": pct,
                "mean_hypers": round(mean_hypers, 2),
            }

        # By domain
        by_dom_data = {}
        for d in domains:
            d_corr = [r for r in correct_recs if r["domain"] == d]
            d_regr = [r for r in regressed_recs if r["domain"] == d]
            d_fail = [r for r in failed_recs if r["domain"] == d]
            by_dom_data[d] = {
                "correct": calc_compression(d_corr),
                "regressed": calc_compression(d_regr),
                "failed": calc_compression(d_fail),
            }

        # Correlation between hypertokens_count and is_error
        hypers_list = [r["hypertokens_count"] for r in c_recs]
        errors_list = [1.0 if not is_correct(r) else 0.0 for r in c_recs]
        
        # Pearson correlation
        n = len(hypers_list)
        mean_h = sum(hypers_list) / n
        mean_e = sum(errors_list) / n
        cov = sum((h - mean_h) * (e - mean_e) for h, e in zip(hypers_list, errors_list))
        var_h = sum((h - mean_h) ** 2 for h in hypers_list)
        var_e = sum((e - mean_e) ** 2 for e in errors_list)
        corr = cov / math.sqrt(var_h * var_e) if (var_h > 0 and var_e > 0) else 0.0

        # Bucketed failure rate by hypertoken count
        buckets = [(0, 0), (1, 10), (11, 30), (31, 50), (51, 9999)]
        bucket_stats = []
        for b_min, b_max in buckets:
            b_recs = [r for r in c_recs if b_min <= r["hypertokens_count"] <= b_max]
            b_errs = [r for r in b_recs if not is_correct(r)]
            label = f"{b_min}-{b_max}" if b_max < 9999 else f"{b_min}+"
            bucket_stats.append({
                "bucket": label,
                "total": len(b_recs),
                "failed": len(b_errs),
                "error_rate": round(len(b_errs) / max(len(b_recs), 1), 4),
            })

        q_vs_comp[c] = {
            "overall_correct": calc_compression(correct_recs),
            "overall_regressed": calc_compression(regressed_recs),
            "overall_failed": calc_compression(failed_recs),
            "by_domain": by_dom_data,
            "correlation_hypers_vs_error": round(corr, 4),
            "bucketed_error_by_hypers": bucket_stats,
        }

    # =========================================================================
    # 2. HYPERTOKEN FAILURE CORRELATION (Steps 100 & 150)
    # =========================================================================
    hyper_corr = {}
    for c in ["predictive_step_100", "predictive_step_150"]:
        c_recs = [r for r in records if r["condition"] == c]
        
        # Length breakdown: 2, 3, 4 subtokens
        length_stats = {2: {"emissions": 0, "in_correct": 0, "in_failed": 0},
                        3: {"emissions": 0, "in_correct": 0, "in_failed": 0},
                        4: {"emissions": 0, "in_correct": 0, "in_failed": 0}}

        cat_stats = defaultdict(lambda: {"emissions": 0, "in_correct": 0, "in_failed": 0})

        for r in c_recs:
            corr = is_correct(r)
            for h in r.get("hypertokens_emitted", []):
                subtoks = h.get("subtokens", [])
                sub_len = len(subtoks)
                if sub_len in length_stats:
                    length_stats[sub_len]["emissions"] += 1
                    if corr:
                        length_stats[sub_len]["in_correct"] += 1
                    else:
                        length_stats[sub_len]["in_failed"] += 1

                cat = categorize_phrase(h.get("phrase", ""))
                cat_stats[cat]["emissions"] += 1
                if corr:
                    cat_stats[cat]["in_correct"] += 1
                else:
                    cat_stats[cat]["in_failed"] += 1

        # Format length & category results
        length_results = {}
        for l, d in length_stats.items():
            tot = d["emissions"]
            fail = d["in_failed"]
            length_results[f"len_{l}"] = {
                "total_emissions": tot,
                "in_correct_outputs": d["in_correct"],
                "in_failed_outputs": fail,
                "emission_failure_rate": round(fail / max(tot, 1), 4),
            }

        cat_results = {}
        for cat, d in cat_stats.items():
            tot = d["emissions"]
            fail = d["in_failed"]
            cat_results[cat] = {
                "total_emissions": tot,
                "in_correct_outputs": d["in_correct"],
                "in_failed_outputs": fail,
                "emission_failure_rate": round(fail / max(tot, 1), 4),
            }

        # First emitted hypertoken involved in each regression
        first_hypers_regressions = []
        for r in c_recs:
            pid = r["prompt_id"]
            orig_r = by_prompt[pid].get("original_phi")
            if orig_r and is_correct(orig_r) and not is_correct(r):
                hypers = r.get("hypertokens_emitted", [])
                first_h = hypers[0] if hypers else None
                first_hypers_regressions.append({
                    "prompt_id": pid,
                    "domain": r["domain"],
                    "first_hypertoken": first_h,
                    "total_hypers": len(hypers),
                    "first_hyper_pos": r.get("first_hypertoken_pos", -1),
                })

        hyper_corr[c] = {
            "length_correlation": length_results,
            "category_correlation": cat_results,
            "first_hypertoken_in_regressions": first_hypers_regressions,
        }

    # =========================================================================
    # 3. PREDICTOR UTILIZATION
    # =========================================================================
    tok = AutoTokenizer.from_pretrained("microsoft/Phi-3.5-mini-instruct")
    with open(PREDICTOR_PATH, "rb") as pf:
        raw_p = pickle.load(pf)
    p_idx = getattr(raw_p, "index", raw_p)
    policy = CappedPredictorPolicy(p_idx, tok, budget=32, max_structural_slots=0, allow_numeric=True, filter_bare_punctuation=True)

    prompt_codebooks: Dict[str, Dict[Tuple[int, ...], int]] = {}
    predicted_phrases_counter = Counter()
    for s in val_data:
        pid = s["id"]
        p_ids = tok.encode(s["prompt"], add_special_tokens=False)
        cb, _ = policy.select_codebook(p_ids)
        prompt_codebooks[pid] = cb
        for tup in cb.keys():
            phr = tok.decode(list(tup))
            predicted_phrases_counter[phr] += 1

    # Measure emissions for Step 100
    p100_recs = [r for r in records if r["condition"] == "predictive_step_100"]
    emitted_phrases_counter_100 = Counter()
    per_prompt_utilization_100 = []

    for r in p100_recs:
        pid = r["prompt_id"]
        cb = prompt_codebooks[pid]
        cb_phrases = set(tok.decode(list(k)) for k in cb.keys())
        emitted_here = set(h["phrase"] for h in r.get("hypertokens_emitted", []))
        emitted_count = len(emitted_here)
        cb_count = len(cb)
        util_rate = emitted_count / max(cb_count, 1)
        per_prompt_utilization_100.append(util_rate)
        for h in r.get("hypertokens_emitted", []):
            emitted_phrases_counter_100[h["phrase"]] += 1

    # Phrases selected often but never emitted
    selected_often_never_emitted = []
    for phr, count in predicted_phrases_counter.most_common():
        if emitted_phrases_counter_100[phr] == 0:
            selected_often_never_emitted.append({"phrase": phr, "times_predicted": count, "times_emitted": 0})

    predictor_util = {
        "mean_phrases_predicted_per_prompt": 32.0,
        "mean_unique_phrases_emitted_per_prompt_step100": round(sum(len(set(h["phrase"] for h in r.get("hypertokens_emitted", []))) for r in p100_recs) / len(p100_recs), 2),
        "mean_utilization_rate_pct_step100": round(sum(per_prompt_utilization_100) / len(per_prompt_utilization_100) * 100, 2),
        "top_emitted_phrases_step100": [{"phrase": phr, "count": c, "category": categorize_phrase(phr)} for phr, c in emitted_phrases_counter_100.most_common(20)],
        "top_predicted_never_emitted": selected_often_never_emitted[:20],
    }

    # =========================================================================
    # 4. STEP 100 VS STEP 150 PAIRED COMPARISON
    # =========================================================================
    step100_vs_150 = {"code": {}, "reasoning": {}, "instruction": {}, "overall": {}}
    
    paired_categories = {
        "both_correct": [],
        "step100_correct_step150_wrong": [],
        "step150_correct_step100_wrong": [],
        "both_wrong": [],
    }
    
    for s in val_data:
        pid = s["id"]
        dom = s["domain"]
        r100 = by_prompt[pid]["predictive_step_100"]
        r150 = by_prompt[pid]["predictive_step_150"]
        c100 = is_correct(r100)
        c150 = is_correct(r150)
        
        if c100 and c150:
            paired_categories["both_correct"].append({"id": pid, "domain": dom})
        elif c100 and not c150:
            paired_categories["step100_correct_step150_wrong"].append({"id": pid, "domain": dom})
        elif not c100 and c150:
            paired_categories["step150_correct_step100_wrong"].append({"id": pid, "domain": dom})
        else:
            paired_categories["both_wrong"].append({"id": pid, "domain": dom})

    for d in domains:
        d_pids = [s["id"] for s in val_data if s["domain"] == d]
        step100_vs_150[d] = {
            "both_correct": sum(1 for x in paired_categories["both_correct"] if x["id"] in d_pids),
            "step100_correct_step150_wrong": sum(1 for x in paired_categories["step100_correct_step150_wrong"] if x["id"] in d_pids),
            "step150_correct_step100_wrong": sum(1 for x in paired_categories["step150_correct_step100_wrong"] if x["id"] in d_pids),
            "both_wrong": sum(1 for x in paired_categories["both_wrong"] if x["id"] in d_pids),
        }

    step100_vs_150["overall"] = {
        "both_correct": len(paired_categories["both_correct"]),
        "step100_correct_step150_wrong": len(paired_categories["step100_correct_step150_wrong"]),
        "step150_correct_step100_wrong": len(paired_categories["step150_correct_step100_wrong"]),
        "both_wrong": len(paired_categories["both_wrong"]),
        "step100_wins": [x["id"] for x in paired_categories["step100_correct_step150_wrong"]],
        "step150_wins": [x["id"] for x in paired_categories["step150_correct_step100_wrong"]],
    }

    # =========================================================================
    # 5. OFFICIAL ZIP2ZIP VS PREDICTIVE RECOVERIES & DELTAS
    # =========================================================================
    off_vs_pred = {}
    for cand in ["predictive_step_100", "predictive_step_150"]:
        recoveries = []
        regressions = []
        for s in val_data:
            pid = s["id"]
            dom = s["domain"]
            r_off = by_prompt[pid]["official_zip2zip"]
            r_cand = by_prompt[pid][cand]
            c_off = is_correct(r_off)
            c_cand = is_correct(r_cand)
            if not c_off and c_cand:
                recoveries.append({"id": pid, "domain": dom})
            elif c_off and not c_cand:
                regressions.append({"id": pid, "domain": dom})
        off_vs_pred[cand] = {
            "predictive_recoveries_count": len(recoveries),
            "predictive_recoveries": recoveries,
            "predictive_regressions_count": len(regressions),
            "predictive_regressions": regressions,
            "net_delta_correct": len(recoveries) - len(regressions),
        }

    # =========================================================================
    # Save Output JSONs
    # =========================================================================
    with open(os.path.join(OUTPUT_DIR, "posthoc_quality_vs_compression.json"), "w", encoding="utf-8") as f:
        json.dump(q_vs_comp, f, indent=2)
    with open(os.path.join(OUTPUT_DIR, "posthoc_hypertoken_correlation.json"), "w", encoding="utf-8") as f:
        json.dump(hyper_corr, f, indent=2)
    with open(os.path.join(OUTPUT_DIR, "posthoc_predictor_utilization.json"), "w", encoding="utf-8") as f:
        json.dump(predictor_util, f, indent=2)
    with open(os.path.join(OUTPUT_DIR, "posthoc_step100_vs_step150.json"), "w", encoding="utf-8") as f:
        json.dump(step100_vs_150, f, indent=2)
    with open(os.path.join(OUTPUT_DIR, "posthoc_official_vs_predictive.json"), "w", encoding="utf-8") as f:
        json.dump(off_vs_pred, f, indent=2)

    print("Post-hoc JSONs saved successfully.")

if __name__ == "__main__":
    main()
