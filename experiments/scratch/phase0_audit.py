"""Phase 0 audit: parameter inventory, checkpoint anatomy, base model hash verification."""
import torch, hashlib, sys, os
sys.path.insert(0, '.'); sys.path.insert(0, 'src')
from zip2zip import Zip2ZipModel

print('=== PHASE 0: ARCHITECTURE AUDIT ===')
print('Loading model (fp16 backbone)...')
model = Zip2ZipModel.from_pretrained(
    'epfl-dlab/zip2zip-Phi-3.5-mini-instruct-v0.1',
    max_codebook_size=32, torch_dtype=torch.float16, low_cpu_mem_usage=True
)

all_params = dict(model.named_parameters())
total_p = sum(p.numel() for p in all_params.values())

groups = {'base_model': 0, 'input_encoder': 0, 'output_encoder': 0, 'other': 0}
for name, p in all_params.items():
    for g in ['base_model', 'input_encoder', 'output_encoder']:
        if name.startswith(g):
            groups[g] += p.numel()
            break
    else:
        groups['other'] += p.numel()

print(f'\nTotal parameters: {total_p:,}  ({total_p/1e9:.3f}B)')
for k, v in groups.items():
    print(f'  {k}: {v:,}  ({v/1e6:.1f}M, {100*v/total_p:.2f}%)')

# Checkpoint contents
ckpt = torch.load(
    'experiments/checkpoints/pure_pred_k32_step100.pt',
    map_location='cpu', weights_only=False
)
print('\n=== CHECKPOINT CONTENTS ===')
print('Keys:', list(ckpt.keys()))
oe_sd = ckpt['output_encoder_state_dict']
print(f'output_encoder tensors: {len(oe_sd)}')
for k, v in oe_sd.items():
    print(f'  {k}: shape={list(v.shape)} dtype={v.dtype}')

# Hash base model tensors BEFORE loading checkpoint
print('\n=== BASE MODEL HASH CHECK ===')
sample_keys = [k for k in all_params if k.startswith('base_model')][:6]
hashes_before = {}
for k in sample_keys:
    t = all_params[k].detach().cpu().to(torch.float32)
    h = hashlib.md5(t.numpy().tobytes()).hexdigest()[:8]
    hashes_before[k] = h
    print(f'  BEFORE | {k[:65]:65s} | {h}')

# Load step100 output_encoder only
model.output_encoder.load_state_dict(oe_sd)

# Hash AFTER
for k in sample_keys:
    t = dict(model.named_parameters())[k].detach().cpu().to(torch.float32)
    h = hashlib.md5(t.numpy().tobytes()).hexdigest()[:8]
    changed = 'CHANGED!' if h != hashes_before[k] else 'unchanged'
    print(f'  AFTER  | {k[:65]:65s} | {h} | {changed}')

# Embedding
emb = all_params.get('base_model.model.embed_tokens.weight')
if emb is not None:
    h = hashlib.md5(emb.detach().cpu().to(torch.float32).numpy().tobytes()).hexdigest()[:8]
    print(f'\n  Embedding hash: {h}  dtype={emb.dtype}  shape={list(emb.shape)}')

lm = all_params.get('base_model.lm_head.weight')
if lm is not None:
    h = hashlib.md5(lm.detach().cpu().to(torch.float32).numpy().tobytes()).hexdigest()[:8]
    print(f'  LM head hash:   {h}  dtype={lm.dtype}  shape={list(lm.shape)}')

has_lora = any('lora' in n.lower() for n in all_params)
print(f'\n  LoRA adapters present: {has_lora}')

opt = ckpt['optimizer_state_dict']
opt_bytes = sum(
    sum(v.numel() * v.element_size() for v in s.values() if isinstance(v, torch.Tensor))
    for s in opt['state'].values()
)
oe_bytes = sum(v.numel() * v.element_size() for v in oe_sd.values())

print('\n=== CHECKPOINT SIZE BREAKDOWN ===')
print(f'  output_encoder weights (fp32): {oe_bytes/1e9:.3f} GB  '
      f'({sum(v.numel() for v in oe_sd.values())/1e6:.1f}M params)')
print(f'  optimizer state (AdamW m+v):   {opt_bytes/1e9:.3f} GB')
print(f'  Total:                         {(oe_bytes+opt_bytes)/1e9:.3f} GB')
step_val = ckpt['step']
loss_val = ckpt['loss']
print(f'  Step: {step_val}  Loss: {loss_val:.4f}')

# Output encoder architecture detail
print('\n=== OUTPUT ENCODER ARCHITECTURE ===')
oe = model.output_encoder
print(f'  Class: {type(oe).__name__}')
total_oe = sum(p.numel() for p in oe.parameters())
print(f'  Parameters: {total_oe:,} ({total_oe/1e6:.1f}M)')
for name, module in oe.named_children():
    n = sum(p.numel() for p in module.parameters())
    print(f'  .{name}: {type(module).__name__}  params={n:,}')

print('\n=== INPUT ENCODER (frozen) ===')
ie = model.input_encoder
total_ie = sum(p.numel() for p in ie.parameters())
print(f'  Class: {type(ie).__name__}')
print(f'  Parameters: {total_ie:,} ({total_ie/1e6:.1f}M)')

print('\nDONE.', flush=True)
