from zip2zip import Zip2ZipTokenizer
from transformers import AutoTokenizer

tok = Zip2ZipTokenizer.from_pretrained('epfl-dlab/zip2zip-Phi-3.5-mini-instruct-v0.1')
base_tok = AutoTokenizer.from_pretrained('microsoft/Phi-3.5-mini-instruct')

# Let's inspect _lzw_decode directly
prompt = "Write a Python function to solve the following problem:\nWrite a function to check whether it follows"
inp = tok(prompt, return_tensors='pt')
prefill_len = inp['input_ids'].shape[1]
print("prefill_len:", prefill_len)

# If full sequence is decoded:
decomp_ids, cb = tok._lzw_decode([inp['input_ids'][0].tolist()])[0]
print("decomp_ids len:", len(decomp_ids))
print("base_tok encode prompt len:", len(base_tok.encode(prompt, add_special_tokens=False)))
