import json, re

with open("data/cached_pure_pred_val_60.json", "r", encoding="utf-8") as f:
    data = json.load(f)

gsm_samples = [d for d in data if d["domain"] == "reasoning"]
print(f"Total reasoning samples: {len(gsm_samples)}")

for s in gsm_samples:
    gt = s["ground_truth_response"]
    m = re.search(r"####\s*(-?[\d,]+(?:\.\d+)?)", gt)
    if m:
        val = m.group(1).replace(",", "")
        print(f"ID: {s['id']}, extracted ground truth: {val}")
    else:
        print("WARNING: Could not extract ground truth for", s["id"], repr(gt[-50:]))
