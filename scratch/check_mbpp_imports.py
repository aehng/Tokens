import json, re

with open("data/cached_pure_pred_val_60.json") as f:
    data = json.load(f)

for d in data:
    if d["domain"] == "code":
        imports = re.findall(r"(?:from\s+\S+\s+import\s+\S+|import\s+\S+)", d["ground_truth_response"])
        if imports:
            print(f"{d['id']}: {imports}")
