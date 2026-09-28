import glob
import json
import os

print("Searching for original_phi or vanilla generation files...")
for pattern in ['experiments/**/*.jsonl', 'scratch/**/*.jsonl', 'data/**/*.jsonl']:
    for f in glob.glob(pattern, recursive=True):
        count = 0
        try:
            with open(f, 'r', encoding='utf-8') as fh:
                for line in fh:
                    if 'original_phi' in line:
                        count += 1
            if count > 0:
                print(f"Found {count} in {f}")
        except Exception:
            pass
