import json, re

with open("data/cached_pure_pred_val_60.json", "r", encoding="utf-8") as f:
    data = json.load(f)

code_samples = [d for d in data if d["domain"] == "code"]
print(f"Total code samples: {len(code_samples)}")

for s in code_samples:
    gt = s["ground_truth_response"]
    tests = re.findall(r"assert\s+.*", gt)
    print(f"ID: {s['id']}, tests found in ground_truth: {len(tests)}")
    if not tests:
        print("WARNING: No tests found in ground truth for", s["id"])
