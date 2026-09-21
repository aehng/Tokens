import time
import torch
import pickle
import json
from transformers import AutoTokenizer, LogitsProcessorList
from zip2zip import Zip2ZipModel
from zip2zip.static_codebook import StaticCodebookManager
from zip2zip.segmenter import segment_tokens_dp

print("Loading test...", flush=True)
with open("experiments/checkpoints/cached_predictor.pkl", "rb") as f:
    predictor = pickle.load(f)

with open("data/cached_pure_pred_val_60.json", "r") as f:
    val_records = json.load(f)

record = val_records[0]
prompt_ids = record["prompt_token_ids"]
initial_vocab_size = 32011
budget_k = 32

p_dict, _ = predictor.select_prompt_conditioned(prompt_ids, budget=budget_k)
pred_phrases = list(p_dict.keys())
comp_len, tiles, _ = segment_tokens_dp(prompt_ids, set(pred_phrases))
seeded_dict = {p: initial_vocab_size + i for i, p in enumerate(pred_phrases)}
resegmented = [tile[0] if len(tile) == 1 else seeded_dict[tile] for tile in tiles]

print(f"Prompt {record['id']} len: {len(prompt_ids)} -> resegmented: {len(resegmented)}", flush=True)

# Test 1 forward step on existing model if possible or load minimal
print("Done setup.", flush=True)
