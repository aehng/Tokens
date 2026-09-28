"""Follow Kaggle canonical continuation generation kernel and download outputs."""

import json
import os
import sys
import time
from pathlib import Path
import requests
from kaggle.api.kaggle_api_extended import KaggleApi
from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest

kernel_slug = "elikearl/tokens-canonical-phi-generation"
out_dir = Path("data/kaggle_generation_output").resolve()
out_dir.mkdir(parents=True, exist_ok=True)

api = KaggleApi()
api.authenticate()

print(f"Following kernel: {kernel_slug}", flush=True)
start_time = time.time()
last_status = ""
last_log_len = 0

while True:
    status_obj = api.kernels_status(kernel_slug)
    status_str = str(getattr(status_obj, "status", ""))
    failure = getattr(status_obj, "failure_message", None)
    elapsed = int(time.time() - start_time)

    # Attempt to fetch live logs
    try:
        with api.build_kaggle_client() as client:
            req = ApiListKernelSessionOutputRequest()
            parts = kernel_slug.split("/")
            req.user_name = parts[0]
            req.kernel_slug = parts[1]
            resp = client.kernels.kernels_api_client.list_kernel_session_output(req)
            if resp and resp.log:
                log_lines = resp.log.splitlines()
                if len(log_lines) > last_log_len:
                    new_lines = log_lines[last_log_len:]
                    last_log_len = len(log_lines)
                    print(f"[{elapsed}s] --- New logs ({len(new_lines)} lines) ---", flush=True)
                    for l in new_lines[-10:]:
                        print(f"  {l}", flush=True)
    except Exception as e:
        pass

    if status_str != last_status:
        print(f"[{elapsed}s] Status change: {status_str} (failure: {failure})", flush=True)
        last_status = status_str

    if any(k in status_str for k in ("COMPLETE", "ERROR", "CANCELLED")):
        print(f"[{elapsed}s] Kernel finished with status: {status_str}", flush=True)
        break

    time.sleep(30)

print("\nDownloading kernel outputs...", flush=True)
try:
    with api.build_kaggle_client() as client:
        req = ApiListKernelSessionOutputRequest()
        parts = kernel_slug.split("/")
        req.user_name = parts[0]
        req.kernel_slug = parts[1]
        resp = client.kernels.kernels_api_client.list_kernel_session_output(req)

        if resp.log:
            Path("scratch/kaggle_generation_logs.txt").write_text(resp.log, encoding="utf-8", errors="replace")
            print("Saved scratch/kaggle_generation_logs.txt")

        for item in resp.files or []:
            dest = out_dir / item.file_name
            dest.parent.mkdir(parents=True, exist_ok=True)
            print(f"Downloading {item.file_name} from {item.url[:60]}...", flush=True)
            r = requests.get(item.url, stream=True)
            with open(dest, "wb") as f:
                for chunk in r.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
            print(f"Downloaded: {item.file_name} ({dest.stat().st_size} bytes)")
except Exception as e:
    print(f"Error during API download: {e}, attempting CLI download...", flush=True)
    os.system(f"kaggle kernels output {kernel_slug} -p {out_dir}")

# Check downloaded files and copy canonical continuations to data/
jsonl_file = out_dir / "canonical_phi_continuations.jsonl"
if jsonl_file.is_file():
    dest_jsonl = Path("data/canonical_phi_continuations.jsonl")
    dest_jsonl.write_bytes(jsonl_file.read_bytes())
    print(f"Copied {jsonl_file} -> {dest_jsonl} ({dest_jsonl.stat().st_size} bytes)", flush=True)

summary_file = out_dir / "canonical_phi_generation_summary.json"
if summary_file.is_file():
    dest_summary = Path("docs/canonical_phi_generation_summary.json")
    dest_summary.write_bytes(summary_file.read_bytes())
    print(f"Copied {summary_file} -> {dest_summary}", flush=True)

print("Done follow_generation.")
