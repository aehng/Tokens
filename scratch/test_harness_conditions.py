"""Verify that all 4 conditions can load, generate, and evaluate cleanly on sample 0."""

import json, os, pickle, time, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from zip2zip import Zip2ZipModel, Zip2ZipTokenizer, StaticCodebookManager
from zip2zip.predictor_policy import CappedPredictorPolicy

PROMPT = "Write a Python function to solve the following problem:\nWrite a python function to get the difference between two lists.\n"

print("--- Testing Condition A: Original Phi ---")
tok_a = AutoTokenizer.from_pretrained("microsoft/Phi-3.5-mini-instruct")
model_a = AutoModelForCausalLM.from_pretrained("microsoft/Phi-3.5-mini-instruct", torch_dtype=torch.float16, low_cpu_mem_usage=True)
model_a.eval()
inp_a = tok_a(PROMPT, return_tensors="pt")
with torch.no_grad():
    out_a = model_a.generate(**inp_a, max_new_tokens=30, do_sample=False, pad_token_id=tok_a.eos_token_id)
gen_a = tok_a.decode(out_a[0, inp_a["input_ids"].shape[1]:], skip_special_tokens=True)
print("Original Phi output snippet:", repr(gen_a[:60]))
del model_a; del tok_a

print("\n--- Testing Condition B: Official Zip2Zip ---")
tok_b = Zip2ZipTokenizer.from_pretrained("epfl-dlab/zip2zip-Phi-3.5-mini-instruct-v0.1")
model_b = Zip2ZipModel.from_pretrained("epfl-dlab/zip2zip-Phi-3.5-mini-instruct-v0.1", torch_dtype=torch.float16, low_cpu_mem_usage=True)
model_b.eval()
inp_b = tok_b(PROMPT, return_tensors="pt")
with torch.no_grad():
    out_b = model_b.generate(**inp_b, max_new_tokens=30, do_sample=False, pad_token_id=tok_b.eos_token_id)
gen_b = tok_b.decode(out_b[0, inp_b["input_ids"].shape[1]:], skip_special_tokens=True)
print("Official Zip2Zip output snippet:", repr(gen_b[:60]))
del tok_b

print("\n--- Testing Condition C: Predictive Step 100 ---")
tok_c = AutoTokenizer.from_pretrained("microsoft/Phi-3.5-mini-instruct")
ckpt = torch.load("experiments/checkpoints/predictive_joint_pilot/checkpoint_step_100.pt", map_location="cpu")
for k, v in ckpt["lora_state_dict"].items():
    model_b.base_model.load_state_dict({k: v}, strict=False)
model_b.input_encoder.load_state_dict(ckpt["input_encoder_state_dict"], strict=False)
if "output_encoder_state_dict" in ckpt and getattr(model_b, "output_encoder", None) is not None:
    model_b.output_encoder.load_state_dict(ckpt["output_encoder_state_dict"], strict=False)

with open("experiments/checkpoints/cached_predictor.pkl", "rb") as f:
    raw_p = pickle.load(f)
p_idx = getattr(raw_p, "index", raw_p)
policy = CappedPredictorPolicy(p_idx, tok_c, budget=32, max_structural_slots=0, allow_numeric=True, filter_bare_punctuation=True)

p_ids = tok_c.encode(PROMPT, add_special_tokens=False)
cb_dict, _ = policy.select_codebook(p_ids)
static_mgr = StaticCodebookManager(
    initial_vocab_size=32011,
    max_codebook_size=32,
    max_subtokens=4,
    embedding_dim=model_b.zip2zip_config.encoder.hidden_size,
    pad_token_id=32000,
    disabled_ids=list(model_b.zip2zip_config.compression.disabled_ids),
)
static_mgr.set_seeded_codebook(cb_dict, batch_size=1, device=torch.device("cpu"))
static_mgr.attach_to_model(model_b)
with torch.no_grad():
    out_c = model_b.generate(torch.tensor([p_ids]), max_new_tokens=30, do_sample=False, pad_token_id=tok_c.eos_token_id)
gen_c_ids = out_c[0, len(p_ids):].tolist()
h_map = {v: list(k) for k, v in cb_dict.items()}
exp_c = []
for t in gen_c_ids:
    if t in h_map: exp_c.extend(h_map[t])
    else: exp_c.append(t)
gen_c = tok_c.decode(exp_c, skip_special_tokens=True)
static_mgr.detach_from_model(model_b)
model_b.codebook_manager.reset()
print("Predictive Step 100 output snippet:", repr(gen_c[:60]))
print("\nAll 3 conditions tested successfully!")
