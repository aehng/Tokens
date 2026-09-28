"""Builder script to package and push the dual-T4 canonical generation kernel to Kaggle.

Implements:
1. Native Phi-3.5-Instruct chat template (apply_chat_template).
2. Official multi-EOS generation contract: [32007, 32001, 32000].
3. Preflight 12-prompt gating (4 code, 4 reasoning, 4 instruction) with deterministic rerun test.
4. Dual-GPU parallel execution (Worker 0 on cuda:0, Worker 1 on cuda:1).
5. Independent resumable JSONL shards (canonical_phi_gpu0.jsonl, canonical_phi_gpu1.jsonl).
6. Post-generation merge and strict 900-prompt validation.
"""

import base64
import gzip
import json
import os
from pathlib import Path

ROOT = Path.cwd()
PACKAGE_DIR = ROOT / "scratch" / "vllm_canonical_generation" / "kernel"
PACKAGE_DIR.mkdir(parents=True, exist_ok=True)

# 1. Read and compress the 900-prompt manifest
MANIFEST_PATH = ROOT / "docs" / "predictor_v2_scaled_dataset_manifest.json"
manifest_bytes = MANIFEST_PATH.read_bytes()
manifest_gzip = gzip.compress(manifest_bytes)
manifest_b64 = base64.b64encode(manifest_gzip).decode("ascii")

print(f"Manifest raw bytes: {len(manifest_bytes):,}")
print(f"Manifest gzip base64 chars: {len(manifest_b64):,}")

# 2. Kernel script
script_code = f'''"""Kaggle Dual-T4 Canonical Phi-3.5 Continuation Generation (900 Prompts).

Native Phi-3.5-Instruct Chat Template Contract + Dual-GPU Execution.
Outputs directly to /kaggle/working/canonical_phi_continuations.jsonl.
"""

import ast
import base64
import copy
import gzip
import hashlib
import json
import multiprocessing as mp
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Tuple

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, GenerationConfig
from transformers.cache_utils import DynamicCache

# Compatibility patch for transformers >= 4.48 / 5.x with Phi-3.5
if not hasattr(DynamicCache, "from_legacy_cache"):
    @classmethod
    def from_legacy_cache(cls, past_key_values=None):
        if isinstance(past_key_values, DynamicCache):
            return past_key_values
        cache = cls()
        if past_key_values is None:
            return cache
        for layer_idx, (key_states, value_states) in enumerate(past_key_values):
            cache.update(key_states, value_states, layer_idx)
        return cache
    DynamicCache.from_legacy_cache = from_legacy_cache

if not hasattr(DynamicCache, "get_usable_length"):
    DynamicCache.get_usable_length = lambda self, *args, **kwargs: self.get_seq_length()


CANONICAL_MODEL_ID = "microsoft/Phi-3.5-mini-instruct"
CANONICAL_BASE_REVISION = "2fe192450127e6a83f7441aef6e3ca586c338b77"

OUTPUT_FINAL_JSONL = Path("/kaggle/working/canonical_phi_continuations.jsonl")
PREFLIGHT_JSON = Path("/kaggle/working/preflight_12_summary.json")
SUMMARY_JSON = Path("/kaggle/working/canonical_phi_generation_summary.json")

EMBEDDED_MANIFEST_B64 = """{manifest_b64}"""


def extract_function_signature(reference: str, *, sample_id: str = "<unknown>") -> str:
    try:
        module = ast.parse(reference)
    except SyntaxError as exc:
        raise ValueError(f"Cannot parse reference for {{sample_id}}: {{exc.msg}}") from exc
    functions = [
        node for node in module.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]
    if len(functions) != 1:
        raise ValueError(f"Expected 1 function, found {{len(functions)}} in {{sample_id}}")
    sig_node = copy.copy(functions[0])
    sig_node.decorator_list = []
    sig_node.body = [ast.Pass()]
    sig_node.type_comment = None
    ast.fix_missing_locations(sig_node)
    stub = ast.unparse(sig_node)
    signature = stub.removesuffix("\\n    pass").rstrip()
    if not signature or not signature.endswith(":"):
        raise ValueError(f"AST did not produce signature for {{sample_id}}")
    return signature


def build_mbpp_prompt(sample: Mapping[str, Any]) -> str:
    sample_id = str(sample.get("prompt_id", sample.get("id", "<unknown>")))
    prompt = sample.get("prompt_text", sample.get("prompt", ""))
    reference = sample.get("reference_response", sample.get("ground_truth_response", ""))
    signature = extract_function_signature(reference, sample_id=sample_id)
    return (
        f"{{prompt.rstrip()}}\\n\\n"
        "Implement this Python function using the required signature:\\n"
        f"```python\\n{{signature}}\\n```"
    )


def format_chat_prompt(tokenizer: AutoTokenizer, item: Mapping[str, Any]) -> Tuple[str, str]:
    dom = item["domain"]
    if dom == "code":
        task_text = build_mbpp_prompt(item)
    else:
        task_text = item["prompt_text"]

    messages = [{{"role": "user", "content": task_text}}]
    rendered_chat = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return task_text, rendered_chat


def run_preflight_12_stage(
    tokenizer: AutoTokenizer,
    model: AutoModelForCausalLM,
    device: str,
    manifest: Dict[str, Any],
) -> Dict[str, Any]:
    print("=" * 80)
    print("STAGE 1: 12-PROMPT PREFLIGHT GATING (4 CODE, 4 REASONING, 4 INSTRUCTION)")
    print("=" * 80)

    prompts = manifest["prompts"]
    code_items = [p for p in prompts.values() if p["domain"] == "code"][:4]
    reasoning_items = [p for p in prompts.values() if p["domain"] == "reasoning"][:4]
    instruction_items = [p for p in prompts.values() if p["domain"] == "instruction"][:4]

    test_items = code_items + reasoning_items + instruction_items
    assert len(test_items) == 12

    # Verify structural rendering on first item of each domain
    for item in [code_items[0], reasoning_items[0], instruction_items[0]]:
        t_text, r_chat = format_chat_prompt(tokenizer, item)
        print(f"\\n--- Verification of Chat Rendering for [{{item['domain'].upper()}}] ({{item['prompt_id']}}) ---")
        print(f"Task text preview: {{repr(t_text[:80])}}")
        print(f"Rendered ending: {{repr(r_chat[-60:])}}")
        assert r_chat.endswith("<|assistant|>\\n") or r_chat.endswith("<|assistant|>"), "Must end with assistant prompt"
        assert "<|end|>" in r_chat, "Must contain <|end|> tag"

    # Assert model generation config
    assert set(model.generation_config.eos_token_id) == {{32007, 32001, 32000}}, (
        f"Unexpected eos_token_id: {{model.generation_config.eos_token_id}}"
    )
    assert model.generation_config.pad_token_id == 32000, (
        f"Unexpected pad_token_id: {{model.generation_config.pad_token_id}}"
    )
    print("\\nGenerationConfig verified: eos_token_id=[32007, 32001, 32000], pad_token_id=32000")

    records = []
    print("\\nExecuting generation for 12 preflight prompts...")
    for idx, item in enumerate(test_items, 1):
        pid = item["prompt_id"]
        dom = item["domain"]
        _, rendered_prompt = format_chat_prompt(tokenizer, item)

        inputs = tokenizer(rendered_prompt, return_tensors="pt").to(device)
        in_len = inputs["input_ids"].shape[1]

        t0 = time.perf_counter()
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=300,
                do_sample=False,
                eos_token_id=[32007, 32001, 32000],
                pad_token_id=32000,
            )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        gen_tokens = out[0, in_len:].tolist()
        num_gen = len(gen_tokens)
        last_tok = gen_tokens[-1] if gen_tokens else None
        eos_reached = last_tok in (32007, 32001, 32000)
        termination_reason = "eos" if eos_reached else "max_new_tokens"

        dec_text = tokenizer.decode(gen_tokens, skip_special_tokens=True)
        raw_text = tokenizer.decode(gen_tokens, skip_special_tokens=False)

        rec = {{
            "prompt_id": pid,
            "domain": dom,
            "generated_token_count": num_gen,
            "termination_reason": termination_reason,
            "termination_token_id": last_tok,
            "continuation_token_ids": gen_tokens,
            "continuation_text": dec_text,
            "raw_continuation_text": raw_text,
            "generation_time_ms": round(elapsed_ms, 2),
        }}
        records.append(rec)
        print(f"  [{{idx:2d}}/12] {{pid:15s}} ({{dom:11s}}): {{num_gen:3d}} toks | stop_tok={{last_tok}} ({{termination_reason:14s}}) in {{elapsed_ms:.0f}}ms")

    # Domain summary
    domain_stats = {{}}
    for dom in ["code", "reasoning", "instruction"]:
        dom_recs = [r for r in records if r["domain"] == dom]
        lens = [r["generated_token_count"] for r in dom_recs]
        eos_cnt = sum(1 for r in dom_recs if r["termination_reason"] == "eos")
        domain_stats[dom] = {{
            "mean_tokens": round(sum(lens) / len(lens), 1),
            "eos_rate": round(eos_cnt / len(dom_recs), 3),
            "max_tokens_rate": round(1.0 - (eos_cnt / len(dom_recs)), 3),
        }}

    print("\\nPreflight Domain Statistics:")
    for dom, stats in domain_stats.items():
        print(f"  {{dom:12s}}: mean_tokens={{stats['mean_tokens']}} | eos_rate={{stats['eos_rate']*100:.1f}}% | max_rate={{stats['max_tokens_rate']*100:.1f}}%")

    # Verify that instruction prompts terminate cleanly on <|end|> (32007)
    inst_recs = [r for r in records if r["domain"] == "instruction"]
    inst_32007_stops = sum(1 for r in inst_recs if r["termination_token_id"] == 32007)
    print(f"\\nInstruction prompts terminating on 32007 (<|end|>): {{inst_32007_stops}} / {{len(inst_recs)}}")
    assert inst_32007_stops >= 2, "Expected at least 2/4 instruction prompts to terminate cleanly on <|end|>"

    # Deterministic rerun test on first prompt
    print("\\nTesting deterministic equality on prompt 1...")
    item0 = test_items[0]
    _, r0_chat = format_chat_prompt(tokenizer, item0)
    in0 = tokenizer(r0_chat, return_tensors="pt").to(device)
    with torch.no_grad():
        out0_rerun = model.generate(
            **in0,
            max_new_tokens=300,
            do_sample=False,
            eos_token_id=[32007, 32001, 32000],
            pad_token_id=32000,
        )
    rerun_toks = out0_rerun[0, in0["input_ids"].shape[1]:].tolist()
    assert rerun_toks == records[0]["continuation_token_ids"], "Deterministic rerun failed!"
    print("PASS: Deterministic rerun matched 100% token-for-token!")

    summary = {{
        "preflight_status": "PASS",
        "records_tested": len(records),
        "domain_stats": domain_stats,
        "instruction_32007_stops": inst_32007_stops,
        "deterministic_rerun": "PASS",
    }}

    PREFLIGHT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\\n================================================================================")
    print("STAGE 1 PREFLIGHT PASSED: ALL GATES SATISFIED")
    print("================================================================================\\n")
    return summary


def worker_generate(
    gpu_id: int,
    shard_prompts: List[Dict[str, Any]],
    output_path: Path,
    manifest_hash: str,
):
    print(f"[WORKER {{gpu_id}}] Starting on cuda:{{gpu_id}} with {{len(shard_prompts)}} prompts...")
    torch.cuda.set_device(gpu_id)
    device = f"cuda:{{gpu_id}}"

    # 1. Load tokenizer & model
    tokenizer = AutoTokenizer.from_pretrained(
        CANONICAL_MODEL_ID,
        revision=CANONICAL_BASE_REVISION,
        trust_remote_code=False,
    )
    model = AutoModelForCausalLM.from_pretrained(
        CANONICAL_MODEL_ID,
        revision=CANONICAL_BASE_REVISION,
        torch_dtype=torch.float16,
        trust_remote_code=False,
    ).to(device)
    model.eval()

    # 2. Check resumability
    completed_ids = set()
    if output_path.is_file():
        with open(output_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    try:
                        rec = json.loads(line)
                        completed_ids.add(rec["prompt_id"])
                    except Exception:
                        pass
    print(f"[WORKER {{gpu_id}}] Resuming: {{len(completed_ids)}} / {{len(shard_prompts)}} already completed.")

    pending = [p for p in shard_prompts if p["prompt_id"] not in completed_ids]
    print(f"[WORKER {{gpu_id}}] Pending prompts to generate: {{len(pending)}}")

    if not pending:
        print(f"[WORKER {{gpu_id}}] Shard completely finished!")
        return

    provenance = {{
        "model_id": CANONICAL_MODEL_ID,
        "model_revision": CANONICAL_BASE_REVISION,
        "device": device,
        "device_name": torch.cuda.get_device_name(gpu_id),
        "torch_version": torch.__version__,
        "dataset_manifest_hash": manifest_hash,
        "chat_template": True,
        "generation_config": {{
            "do_sample": False,
            "max_new_tokens": 300,
            "eos_token_id": [32007, 32001, 32000],
            "pad_token_id": 32000,
        }},
    }}

    out_fh = open(output_path, "a", encoding="utf-8")
    total_tokens = 0
    t_start = time.perf_counter()

    for idx, item in enumerate(pending, 1):
        pid = item["prompt_id"]
        dom = item["domain"]
        split = item["split"]

        task_text, rendered_prompt = format_chat_prompt(tokenizer, item)

        p_tokens = tokenizer.encode(rendered_prompt, add_special_tokens=False)
        p_len = len(p_tokens)
        input_ids = torch.tensor([p_tokens], dtype=torch.long, device=device)
        attention_mask = torch.ones_like(input_ids)

        t0 = time.perf_counter()
        with torch.no_grad():
            output_seq = model.generate(
                input_ids,
                attention_mask=attention_mask,
                max_new_tokens=300,
                do_sample=False,
                eos_token_id=[32007, 32001, 32000],
                pad_token_id=32000,
            )
        gen_time_ms = (time.perf_counter() - t0) * 1000.0

        gen_tokens = output_seq[0, p_len:].tolist()
        num_gen = len(gen_tokens)
        total_tokens += num_gen

        last_tok = gen_tokens[-1] if gen_tokens else None
        eos_reached = last_tok in (32007, 32001, 32000)
        termination_reason = "eos" if eos_reached else "max_new_tokens"

        continuation_text = tokenizer.decode(gen_tokens, skip_special_tokens=True)
        raw_continuation_text = tokenizer.decode(gen_tokens, skip_special_tokens=False)

        rec = {{
            "prompt_id": pid,
            "domain": dom,
            "split": split,
            "task_prompt_text": task_text,
            "rendered_prompt_text": rendered_prompt,
            "prompt_token_ids": p_tokens,
            "continuation_text": continuation_text,
            "raw_continuation_text": raw_continuation_text,
            "continuation_token_ids": gen_tokens,
            "generated_token_count": num_gen,
            "num_continuation_tokens": num_gen,
            "termination_reason": termination_reason,
            "termination_token_id": last_tok,
            "hit_max_new_tokens": (termination_reason == "max_new_tokens"),
            "eos_reached": eos_reached,
            "generation_time_ms": round(gen_time_ms, 2),
            "provenance": provenance,
        }}

        out_fh.write(json.dumps(rec, ensure_ascii=False) + "\\n")
        out_fh.flush()

        if idx % 25 == 0 or idx == len(pending):
            elapsed = time.perf_counter() - t_start
            tok_per_sec = total_tokens / max(0.1, elapsed)
            print(
                f"[GPU {{gpu_id}} | {{idx:3d}}/{{len(pending)}}] Generated {{num_gen:3d}} toks for {{pid}} ({{dom:11s}}) in {{gen_time_ms:.0f}}ms | Stop: {{last_tok}} ({{termination_reason}}) | Throughput: {{tok_per_sec:.1f}} tok/s | Elapsed: {{elapsed/60:.1f}}m",
                flush=True,
            )

    out_fh.close()
    print(f"[WORKER {{gpu_id}}] Completed all prompts successfully!")


def main():
    print("=" * 80)
    print("CANONICAL PHI-3.5 CHAT-TEMPLATE GENERATION PIPELINE (DUAL TESLA T4)")
    print("=" * 80)

    # 1. Unpack manifest
    raw_manifest = gzip.decompress(base64.b64decode(EMBEDDED_MANIFEST_B64)).decode("utf-8")
    manifest = json.loads(raw_manifest)
    prompts_dict = manifest["prompts"]
    all_prompts = list(prompts_dict.values())
    manifest_hash = manifest.get("dataset_manifest_hash", "")
    print(f"Unpacked manifest with {{len(all_prompts)}} prompts. Hash: {{manifest_hash}}")

    # 2. Hardware Topology
    gpu_count = torch.cuda.device_count()
    print(f"CUDA GPUs detected: {{gpu_count}}")
    for i in range(gpu_count):
        print(f"  GPU {{i}}: {{torch.cuda.get_device_name(i)}} ({{torch.cuda.get_device_properties(i).total_memory / (1024**3):.2f}} GB)")

    # 3. STAGE 1: Preflight 12-Prompt Gating
    print("\\nInitializing preflight on GPU 0...")
    tok_preflight = AutoTokenizer.from_pretrained(
        CANONICAL_MODEL_ID,
        revision=CANONICAL_BASE_REVISION,
        trust_remote_code=False,
    )
    model_preflight = AutoModelForCausalLM.from_pretrained(
        CANONICAL_MODEL_ID,
        revision=CANONICAL_BASE_REVISION,
        torch_dtype=torch.float16,
        trust_remote_code=False,
    ).to("cuda:0")
    model_preflight.eval()

    preflight_summary = run_preflight_12_stage(tok_preflight, model_preflight, "cuda:0", manifest)

    # Free preflight model from GPU 0 to ensure 100% clean VRAM for workers
    del model_preflight
    del tok_preflight
    torch.cuda.empty_cache()
    print("Preflight model unloaded from GPU 0. Ready for dual-worker execution.")

    # 4. STAGE 2: Partition Prompts and Launch Dual Workers
    shard0_prompts = all_prompts[0::2]  # Even indices (450 prompts)
    shard1_prompts = all_prompts[1::2]  # Odd indices (450 prompts)
    assert len(shard0_prompts) + len(shard1_prompts) == 900

    shard0_path = Path("/kaggle/working/canonical_phi_gpu0.jsonl")
    shard1_path = Path("/kaggle/working/canonical_phi_gpu1.jsonl")

    print("\\n" + "=" * 80)
    print("STAGE 2: LAUNCHING PARALLEL WORKERS ON DUAL TESLA T4s")
    print(f"Worker 0 -> cuda:0 ({{len(shard0_prompts)}} prompts) -> {{shard0_path.name}}")
    print(f"Worker 1 -> cuda:1 ({{len(shard1_prompts)}} prompts) -> {{shard1_path.name}}")
    print("=" * 80 + "\\n")

    mp.set_start_method("spawn", force=True)
    p0 = mp.Process(target=worker_generate, args=(0, shard0_prompts, shard0_path, manifest_hash))
    p1 = mp.Process(target=worker_generate, args=(1, shard1_prompts, shard1_path, manifest_hash))

    t_all_start = time.perf_counter()
    p0.start()
    p1.start()

    p0.join()
    p1.join()

    assert p0.exitcode == 0, f"Worker 0 exited with error code {{p0.exitcode}}"
    assert p1.exitcode == 0, f"Worker 1 exited with error code {{p1.exitcode}}"

    total_duration_sec = time.perf_counter() - t_all_start
    print(f"\\nBoth workers completed in {{total_duration_sec/60:.2f}} minutes!")

    # 5. STAGE 3: Merge, Deduplicate, and Validate
    print("\\n" + "=" * 80)
    print("STAGE 3: MERGING AND STRICT VALIDATION")
    print("=" * 80)

    all_records = []
    seen_ids = set()

    for p in [shard0_path, shard1_path]:
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    pid = r["prompt_id"]
                    assert pid not in seen_ids, f"Duplicate prompt ID detected: {{pid}}"
                    seen_ids.add(pid)
                    all_records.append(r)

    print(f"Merged total records: {{len(all_records)}}")
    assert len(all_records) == 900, f"Expected exactly 900 records, got {{len(all_records)}}"

    expected_ids = set(p["prompt_id"] for p in all_prompts)
    missing_ids = expected_ids - seen_ids
    assert not missing_ids, f"Missing prompt IDs: {{len(missing_ids)}}"

    # Sort deterministically by prompt_id
    all_records.sort(key=lambda x: x["prompt_id"])

    # Write merged canonical file
    with open(OUTPUT_FINAL_JSONL, "w", encoding="utf-8") as f:
        for r in all_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\\n")
    print(f"Wrote merged canonical JSONL to {{OUTPUT_FINAL_JSONL}} ({{OUTPUT_FINAL_JSONL.stat().st_size:,}} bytes)")

    # Compute hash of all continuation texts
    hasher = hashlib.sha256()
    for r in all_records:
        line = f"{{r['prompt_id']}}|{{r['domain']}}|{{r['continuation_text']}}"
        hasher.update(line.encode("utf-8"))
    continuations_hash = hasher.hexdigest()

    total_tokens = sum(r["generated_token_count"] for r in all_records)
    summary = {{
        "total_prompts_generated": len(all_records),
        "total_tokens_generated": total_tokens,
        "continuations_sha256": continuations_hash,
        "dataset_manifest_hash": manifest_hash,
        "generation_contract": {{
            "chat_template": True,
            "max_new_tokens": 300,
            "do_sample": False,
            "eos_token_id": [32007, 32001, 32000],
            "pad_token_id": 32000,
        }},
        "domain_counts": {{
            "code": sum(1 for r in all_records if r["domain"] == "code"),
            "reasoning": sum(1 for r in all_records if r["domain"] == "reasoning"),
            "instruction": sum(1 for r in all_records if r["domain"] == "instruction"),
        }},
        "split_counts": {{
            "train": sum(1 for r in all_records if r["split"] == "train"),
            "dev": sum(1 for r in all_records if r["split"] == "dev"),
            "final": sum(1 for r in all_records if r["split"] == "final"),
        }},
        "termination_stats": {{
            "eos_terminated": sum(1 for r in all_records if r["termination_reason"] == "eos"),
            "max_new_tokens_truncated": sum(1 for r in all_records if r["termination_reason"] == "max_new_tokens"),
            "termination_tokens": {{
                "32007 (<|end|>)": sum(1 for r in all_records if r["termination_token_id"] == 32007),
                "32000 (<|endoftext|>)": sum(1 for r in all_records if r["termination_token_id"] == 32000),
                "32001 (<|assistant|>)": sum(1 for r in all_records if r["termination_token_id"] == 32001),
            }},
        }},
        "preflight_summary": preflight_summary,
        "total_wall_time_seconds": round(total_duration_sec, 2),
    }}

    with open(SUMMARY_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Summary written to {{SUMMARY_JSON}}:")
    print(json.dumps(summary, indent=2))
    print(f"\\nContinuations SHA-256: {{continuations_hash}}")
    print("=" * 80)
    print("ALL STAGES COMPLETED AND VERIFIED SUCCESSFULLY")
    print("=" * 80)


if __name__ == "__main__":
    main()
'''

script_file = PACKAGE_DIR / "tokens-vllm-predictive-poc.py"
script_file.write_text(script_code, encoding="utf-8")
print(f"Wrote dual-T4 script to {script_file} ({len(script_code):,} chars)")

# Metadata
kernel_meta = {
    "id": "elikearl/tokens-canonical-phi-generation",
    "title": "Tokens Canonical Phi Generation",
    "code_file": "tokens-vllm-predictive-poc.py",
    "language": "python",
    "kernel_type": "script",
    "is_private": True,
    "enable_gpu": True,
    "enable_tpu": False,
    "enable_internet": True,
    "keywords": ["gpu"],
    "dataset_sources": [
        "elikearl/tokens-vllm-predictive-source"
    ],
    "kernel_sources": [],
    "competition_sources": [],
    "model_sources": [],
    "machine_shape": "NvidiaTeslaT4"
}

meta_file = PACKAGE_DIR / "kernel-metadata.json"
meta_file.write_text(json.dumps(kernel_meta, indent=2) + "\n", encoding="utf-8")
print(f"Wrote metadata to {meta_file}")
print("Ready to push!")
