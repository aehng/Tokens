import json

with open("experiments/checkpoints/quality_benchmark/tier1_runs/3de046a1b858dc7a/raw_results.jsonl") as f:
    lines = [json.loads(l) for l in f]

by_prompt = {}
for l in lines:
    by_prompt.setdefault(l['prompt_id'], {})[l['condition']] = l

deltas_16 = []
deltas_32 = []
print(f"{'Prompt ID':12s} {'Steps':>5s} | {'NoGate (s)':>10s} | {'Top16 (s)':>10s} {'d_ms/st':>8s} | {'Top32 (s)':>10s} {'d_ms/st':>8s}")
print("-" * 65)
for pid, conds in by_prompt.items():
    no = conds['predictive_step_100_compressed_prompt']
    g16 = conds['predictive_step_100_compressed_prompt_gated_top16']
    g32 = conds['predictive_step_100_compressed_prompt_gated_top32']
    steps = no['decode_steps']
    d_dt_16 = (g16['decode_time_s'] - no['decode_time_s']) / steps * 1000.0
    d_dt_32 = (g32['decode_time_s'] - no['decode_time_s']) / steps * 1000.0
    deltas_16.append(d_dt_16)
    deltas_32.append(d_dt_32)
    print(f"{pid:12s} {steps:5d} | {no['decode_time_s']:10.2f} | {g16['decode_time_s']:10.2f} {d_dt_16:8.1f} | {g32['decode_time_s']:10.2f} {d_dt_32:8.1f}")

print("-" * 65)
print(f"Mean Top-16 overhead: {sum(deltas_16)/len(deltas_16):.2f} ms/decode step")
print(f"Mean Top-32 overhead: {sum(deltas_32)/len(deltas_32):.2f} ms/decode step")
