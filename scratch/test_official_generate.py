import time, torch
from zip2zip import Zip2ZipModel, Zip2ZipTokenizer

print("Loading official Zip2Zip model and tokenizer...")
model_id = "epfl-dlab/zip2zip-Phi-3.5-mini-instruct-v0.1"
tokenizer = Zip2ZipTokenizer.from_pretrained(model_id)
model = Zip2ZipModel.from_pretrained(
    model_id,
    torch_dtype=torch.float16,
    low_cpu_mem_usage=True,
)
model.eval()

prompt = "Write a Python function to solve the following problem:\nWrite a python function to get the difference between two lists.\n"
inputs = tokenizer(prompt, return_tensors="pt")
prompt_len = inputs["input_ids"].shape[1]
print("Prompt compressed token count:", prompt_len)

t0 = time.perf_counter()
with torch.no_grad():
    out = model.generate(
        **inputs,
        max_new_tokens=80,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
    )
t_gen = time.perf_counter() - t0

gen_ids = out[0, prompt_len:].tolist()
decoded = tokenizer.decode(gen_ids, skip_special_tokens=True)
print(f"Generation took {t_gen:.2f}s, generated {len(gen_ids)} decode steps.")
print("Decoded snippet:\n", repr(decoded[:150]))
print("Any dynamic tokens in output?", any(t >= 32011 for t in gen_ids))
