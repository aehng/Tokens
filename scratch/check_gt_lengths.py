import json
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("microsoft/Phi-3.5-mini-instruct")
with open("data/cached_pure_pred_val_60.json", "r", encoding="utf-8") as f:
    data = json.load(f)

for dom in ["code", "reasoning", "instruction"]:
    samples = [d for d in data if d["domain"] == dom]
    lengths = [len(tokenizer.encode(s["ground_truth_response"], add_special_tokens=False)) for s in samples]
    print(f"Domain: {dom:12s} | Max GT tokens: {max(lengths):4d} | Mean GT tokens: {sum(lengths)/len(lengths):6.1f} | 95th percentile: {sorted(lengths)[int(len(lengths)*0.95)]}")
