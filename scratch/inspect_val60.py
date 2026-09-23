import json

with open("data/cached_pure_pred_val_60.json", "r", encoding="utf-8") as f:
    data = json.load(f)

print("Total samples:", len(data))
for dom in ["code", "reasoning", "instruction"]:
    samples = [d for d in data if d["domain"] == dom]
    print(f"\n--- Domain: {dom} (Count: {len(samples)}) ---")
    s = samples[0]
    print(f"ID: {s['id']}")
    print(f"Prompt preview: {repr(s['prompt'][:150])}")
    print(f"Ground truth preview: {repr(s['ground_truth_response'][:150])}")
