"""Inspect the LoRA structure already in the EPFL Zip2Zip checkpoint."""
import torch, sys
sys.path.insert(0, '.'); sys.path.insert(0, 'src')
from zip2zip import Zip2ZipModel

print('Loading model...')
model = Zip2ZipModel.from_pretrained(
    'epfl-dlab/zip2zip-Phi-3.5-mini-instruct-v0.1',
    max_codebook_size=32, torch_dtype=torch.float16, low_cpu_mem_usage=True
)

all_params = dict(model.named_parameters())

# Find all LoRA-related param names
lora_names = [n for n in all_params if 'lora' in n.lower()]
base_names  = [n for n in all_params if 'base_layer' in n.lower() or 'base_model' in n.lower()]

print(f'\nTotal params: {sum(p.numel() for p in all_params.values())/1e6:.1f}M')
print(f'LoRA param names ({len(lora_names)}):')
for n in lora_names[:30]:
    p = all_params[n]
    print(f'  {n}  shape={list(p.shape)}  dtype={p.dtype}')
if len(lora_names) > 30:
    print(f'  ... and {len(lora_names)-30} more')

lora_total = sum(all_params[n].numel() for n in lora_names)
print(f'\nLoRA total params: {lora_total:,} ({lora_total/1e6:.2f}M)')

# Summarise LoRA targets
import re
targets = set()
for n in lora_names:
    m = re.search(r'(self_attn\.\w+|mlp\.\w+)', n)
    if m:
        targets.add(m.group(1))
print(f'LoRA target modules: {sorted(targets)}')

# Check which LoRA params require grad
lora_trainable = [n for n in lora_names if all_params[n].requires_grad]
print(f'LoRA trainable (requires_grad=True): {len(lora_trainable)} / {len(lora_names)}')
for n in lora_trainable[:10]:
    print(f'  {n}')

# Check peft_type
inner = model.base_model
print(f'\nbase_model type: {type(inner).__name__}')
inner2 = getattr(inner, 'base_model', None)
print(f'base_model.base_model type: {type(inner2).__name__ if inner2 else "N/A"}')
if hasattr(inner2, 'peft_type'):
    print(f'peft_type: {inner2.peft_type}')
if hasattr(inner, 'peft_type'):
    print(f'peft_type (inner): {inner.peft_type}')

# Try to get peft config
try:
    from peft import PeftModel
    if isinstance(inner, PeftModel):
        cfg = inner.peft_config
        for k, v in cfg.items():
            print(f'PEFT config [{k}]:')
            print(f'  r={v.r}, alpha={v.lora_alpha}, dropout={v.lora_dropout}')
            print(f'  target_modules={v.target_modules}')
            print(f'  bias={v.bias}')
except Exception as e:
    print(f'PEFT config read error: {e}')

print('\nDONE.', flush=True)
