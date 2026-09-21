import torch
import pickle
import time
from zip2zip import Zip2ZipModel
from zip2zip.static_codebook import StaticCodebookManager

print("Testing mixed precision setup...", flush=True)

# 1. Load model in float16
print("Loading model in float16...", flush=True)
t0 = time.time()
model = Zip2ZipModel.from_pretrained(
    "epfl-dlab/zip2zip-Phi-3.5-mini-instruct-v0.1",
    max_codebook_size=32,
    torch_dtype=torch.float16,
    low_cpu_mem_usage=True,
).to("cpu")
print(f"Model loaded in {time.time() - t0:.2f}s.", flush=True)

# 2. Output encoder in float32 for CPU autograd
model.output_encoder.to(torch.float32)
for p in model.base_model.parameters():
    p.requires_grad = False
for p in model.input_encoder.parameters():
    p.requires_grad = False
for p in model.output_encoder.parameters():
    p.requires_grad = True

model.base_model.lm_head.detach_input = True

# 3. Load 1 training sample
with open("data/cached_pure_pred_train_2k.pkl", "rb") as f:
    samples = pickle.load(f)
sample = samples[0]

input_ids = torch.tensor([sample["input_ids"]], dtype=torch.long)
labels = torch.tensor([sample["labels"]], dtype=torch.long)
seeded_dict = sample["seeded_dict"]

initial_vocab_size = 32011
dim = 3072
pad_id = 32000
disabled_ids = list(model.zip2zip_config.compression.disabled_ids)

static_mgr = StaticCodebookManager(
    initial_vocab_size=initial_vocab_size,
    max_codebook_size=32,
    max_subtokens=3,
    embedding_dim=dim,
    pad_token_id=pad_id,
    disabled_ids=disabled_ids,
)
static_mgr.set_seeded_codebook(seeded_dict, batch_size=1, device=torch.device("cpu"))
static_mgr.attach_to_model(model)
static_mgr.reset(clear_caches=True)

# Forward pass
print("Running forward pass...", flush=True)
t1 = time.time()
try:
    outputs = model(input_ids=input_ids, labels=labels)
    loss = outputs.loss
    print(f"Forward loss: {loss.item():.4f} in {time.time() - t1:.2f}s", flush=True)
    
    # Backward pass
    t2 = time.time()
    loss.backward()
    print(f"Backward complete in {time.time() - t2:.2f}s", flush=True)
    
    # Verify gradients
    grads = [p.grad for p in model.output_encoder.parameters() if p.grad is not None]
    print(f"Output encoder params with grad: {len(grads)}/{len(list(model.output_encoder.parameters()))}", flush=True)
    print("SUCCESS: Mixed precision forward + backward works!", flush=True)
except Exception as e:
    print(f"Error: {e}", flush=True)
    import traceback
    traceback.print_exc()
