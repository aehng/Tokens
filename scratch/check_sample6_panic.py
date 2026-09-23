import json, torch
from zip2zip import Zip2ZipModel, Zip2ZipTokenizer
from transformers import AutoTokenizer

data = json.load(open('data/cached_pure_pred_val_60.json'))
s = data[5] # mbpp_74
tok = Zip2ZipTokenizer.from_pretrained('epfl-dlab/zip2zip-Phi-3.5-mini-instruct-v0.1')
base_tok = AutoTokenizer.from_pretrained('microsoft/Phi-3.5-mini-instruct')
model = Zip2ZipModel.from_pretrained(
    'epfl-dlab/zip2zip-Phi-3.5-mini-instruct-v0.1',
    torch_dtype=torch.float16,
    low_cpu_mem_usage=True,
)
model.eval()

prompt_text = s["prompt"]
base_prompt_ids = base_tok.encode(prompt_text, add_special_tokens=False)
base_prompt_len = len(base_prompt_ids)

inputs = tok(prompt_text, return_tensors='pt')
prefill_len = inputs['input_ids'].shape[1]
with torch.no_grad():
    out = model.generate(
        **inputs,
        max_new_tokens=300,
        do_sample=False,
        pad_token_id=tok.eos_token_id,
    )

full_ids = out[0].tolist()
gen_ids = out[0, prefill_len:].tolist()
decode_steps = len(gen_ids)

full_base_ids, _ = tok._lzw_decode([full_ids])[0]
generated_base_ids = full_base_ids[base_prompt_len:]
output_text = base_tok.decode(generated_base_ids, skip_special_tokens=True)
expanded_output_tokens = len(generated_base_ids)

print("decode_steps:", decode_steps)
print("expanded_output_tokens:", expanded_output_tokens)
print("output_text snippet:", repr(output_text[:120]))
