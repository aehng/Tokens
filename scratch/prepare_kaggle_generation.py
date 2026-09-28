"""Builder script to package the self-contained Kaggle generation kernel.

Embeds:
- docs/predictor_v2_scaled_dataset_manifest.json as gzipped base64 payload
- Canonical generation loop with streaming JSONL writes to /kaggle/working/canonical_phi_continuations.jsonl
- Provenance recording and progress flushing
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

# 2. Write kernel script
script_code = f'''"""Kaggle Script: Generate Canonical Microsoft Phi-3.5 Continuations for 900 Prompts.

Self-contained GPU batch generation script.
Outputs directly to /kaggle/working/canonical_phi_continuations.jsonl
"""

import ast
import base64
import copy
import gzip
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any, Mapping

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

# Compatibility patch for transformers >= 4.48 / 5.x with Phi-3.5 trust_remote_code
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
OUTPUT_JSONL = Path("/kaggle/working/canonical_phi_continuations.jsonl")
SUMMARY_JSON = Path("/kaggle/working/canonical_phi_generation_summary.json")

# Embedded gzipped base64 manifest (900 prompts)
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


def main():
    print("=" * 80)
    print("KAGGLE CANONICAL PHI-3.5 CONTINUATION GENERATION (900 PROMPTS)")
    print("=" * 80)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {{device}}")
    if device == "cuda":
        print(f"GPU: {{torch.cuda.get_device_name(0)}} (Total memory: {{torch.cuda.get_device_properties(0).total_memory / (1024**3):.2f}} GB)")

    # 1. Unpack manifest
    raw_manifest = gzip.decompress(base64.b64decode(EMBEDDED_MANIFEST_B64)).decode("utf-8")
    manifest = json.loads(raw_manifest)
    prompts_dict = manifest["prompts"]
    print(f"Unpacked manifest with {{len(prompts_dict)}} prompts.")
    print(f"Dataset Manifest Hash: {{manifest.get('dataset_manifest_hash')}}")

    # 2. Check restartability
    completed_ids = set()
    if OUTPUT_JSONL.is_file():
        with open(OUTPUT_JSONL, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    try:
                        rec = json.loads(line)
                        completed_ids.add(rec["prompt_id"])
                    except Exception:
                        pass
    print(f"Already completed: {{len(completed_ids)}} / {{len(prompts_dict)}}")

    pending = [p for pid, p in prompts_dict.items() if pid not in completed_ids]
    print(f"Pending prompts to generate: {{len(pending)}}")

    if not pending:
        print("All 900 prompts already generated! Exiting cleanly.")
        return

    # 3. Load Tokenizer & Model
    print(f"Loading tokenizer from {{CANONICAL_MODEL_ID}} (rev {{CANONICAL_BASE_REVISION[:8]}})...")
    tokenizer = AutoTokenizer.from_pretrained(
        CANONICAL_MODEL_ID,
        revision=CANONICAL_BASE_REVISION,
        trust_remote_code=False,
    )

    print(f"Loading model in float16 on {{device}}...")
    t_load_start = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(
        CANONICAL_MODEL_ID,
        revision=CANONICAL_BASE_REVISION,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        trust_remote_code=False,
    ).to(device)
    model.eval()
    print(f"Model loaded in {{time.perf_counter() - t_load_start:.1f}}s")

    provenance = {{
        "model_id": CANONICAL_MODEL_ID,
        "model_revision": CANONICAL_BASE_REVISION,
        "device": device,
        "device_name": torch.cuda.get_device_name(0) if device == "cuda" else platform.processor(),
        "torch_version": torch.__version__,
        "dataset_manifest_hash": manifest.get("dataset_manifest_hash"),
        "generation_config": {{
            "do_sample": False,
            "temperature": 0.0,
            "max_new_tokens": 300,
            "pad_token_id": tokenizer.eos_token_id or 32000,
            "eos_token_id": tokenizer.eos_token_id or 32000,
        }},
    }}

    # 4. Generate loop (batch size 1 for exact sequential reproducibility)
    out_fh = open(OUTPUT_JSONL, "a", encoding="utf-8")
    total_tokens = 0
    t_start = time.perf_counter()

    for idx, item in enumerate(pending, 1):
        pid = item["prompt_id"]
        dom = item["domain"]
        split = item["split"]

        if dom == "code":
            prompt_text = build_mbpp_prompt(item)
        else:
            prompt_text = item["prompt_text"]

        p_tokens = tokenizer.encode(prompt_text, add_special_tokens=False)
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
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        gen_time_ms = (time.perf_counter() - t0) * 1000.0

        gen_tokens = output_seq[0, p_len:].tolist()
        num_gen = len(gen_tokens)
        total_tokens += num_gen
        continuation_text = tokenizer.decode(gen_tokens, skip_special_tokens=True)

        rec = {{
            "prompt_id": pid,
            "domain": dom,
            "split": split,
            "prompt_text": prompt_text,
            "prompt_token_ids": p_tokens,
            "continuation_text": continuation_text,
            "continuation_token_ids": gen_tokens,
            "num_continuation_tokens": num_gen,
            "hit_max_new_tokens": num_gen >= 300,
            "eos_reached": (tokenizer.eos_token_id in gen_tokens),
            "generation_time_ms": round(gen_time_ms, 2),
            "provenance": provenance,
        }}

        out_fh.write(json.dumps(rec, ensure_ascii=False) + "\\n")
        out_fh.flush()

        if idx % 20 == 0 or idx == len(pending):
            elapsed = time.perf_counter() - t_start
            tok_per_sec = total_tokens / max(0.1, elapsed)
            print(f"[{{idx}}/{{len(pending)}}] Generated {{num_gen}} tokens for {{pid}} ({{dom}}) in {{gen_time_ms:.0f}}ms | Overall: {{tok_per_sec:.1f}} tok/s | Elapsed: {{elapsed/60:.1f}}m", flush=True)

    out_fh.close()
    print("\\nGeneration loop completed successfully!")

    # 5. Output Summary
    all_records = []
    with open(OUTPUT_JSONL, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                all_records.append(json.loads(line))

    # Compute hash of all continuation texts
    hasher = hashlib.sha256()
    for r in sorted(all_records, key=lambda x: x["prompt_id"]):
        line = f"{{r['prompt_id']}}|{{r['domain']}}|{{r['continuation_text']}}"
        hasher.update(line.encode("utf-8"))
    continuations_hash = hasher.hexdigest()

    summary = {{
        "total_prompts_generated": len(all_records),
        "total_tokens_generated": total_tokens,
        "continuations_sha256": continuations_hash,
        "dataset_manifest_hash": manifest.get("dataset_manifest_hash"),
        "provenance": provenance,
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
        "elapsed_seconds": round(time.perf_counter() - t_start, 2),
    }}

    with open(SUMMARY_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Summary written to {{SUMMARY_JSON}}:")
    print(json.dumps(summary, indent=2))
    print(f"Continuations SHA-256: {{continuations_hash}}")


if __name__ == "__main__":
    main()
'''

script_file = PACKAGE_DIR / "tokens-vllm-predictive-poc.py"
script_file.write_text(script_code, encoding="utf-8")
print(f"Wrote kernel script to {script_file} ({len(script_code):,} chars)")

# 3. Write metadata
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
print(f"Wrote kernel metadata to {meta_file}")
print("Packaging complete! Ready to push via 'kaggle kernels push -p scratch/vllm_canonical_generation/kernel'")
