"""Official Zip2Zip path: LZW tokenizer + the trained model, no extra calibration.

This is the procedure in the Zip2Zip paper. The prompt is compressed with LZW,
the model generates in that compressed space, and the tokenizer decompresses.
"""
import json
import os
import sys

import torch
from transformers import LogitsProcessor, LogitsProcessorList

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "src")))

from zip2zip import Zip2ZipModel
from zip2zip.tokenizer import Zip2ZipTokenizer

MODEL = "epfl-dlab/zip2zip-Phi-3.5-mini-instruct-v0.1"
MAX_NEW = 40


class MaskHyper(LogitsProcessor):
    def __init__(self, vocab_size: int) -> None:
        self.vocab_size = vocab_size

    def __call__(self, input_ids, scores):
        if scores.shape[-1] > self.vocab_size:
            scores = scores.clone()
            scores[..., self.vocab_size :] = float("-inf")
        return scores


def main():
    torch.set_num_threads(8)
    val = json.load(open("data/cached_pure_pred_val_60.json", encoding="utf-8"))
    probes = [val[0], val[20], val[40]]
    print("Loading official Zip2Zip model and tokenizer...", flush=True)
    model = Zip2ZipModel.from_pretrained(
        MODEL,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
    ).eval()
    tokenizer = Zip2ZipTokenizer.from_pretrained(MODEL)
    initial = tokenizer.initial_vocab_size
    print(
        f"initial_vocab={initial} max_codebook={tokenizer.max_codebook_size} "
        f"max_subtokens={tokenizer.max_subtokens}",
        flush=True,
    )

    for rec in probes:
        prompt = rec["prompt"]
        print("\n" + "=" * 70, flush=True)
        print(rec["id"], rec["domain"], flush=True)

        base_ids = tokenizer.hf_tokenizer(prompt, return_tensors="pt").input_ids
        with torch.no_grad():
            base_out = model.base_model.generate(
                input_ids=base_ids,
                max_new_tokens=MAX_NEW,
                do_sample=False,
                logits_processor=LogitsProcessorList([MaskHyper(initial)]),
            )
        base_new = base_out[0, base_ids.shape[1] :].tolist()
        print("BASE:", tokenizer.hf_tokenizer.decode(base_new, skip_special_tokens=True), flush=True)

        z_inputs = tokenizer(prompt, return_tensors="pt")
        z_len = z_inputs["input_ids"].shape[1]
        with torch.no_grad():
            z_out = model.generate(
                **z_inputs,
                max_new_tokens=MAX_NEW,
                do_sample=False,
            )
        gen = z_out[0, z_len:].tolist()
        hypers = [t for t in gen if t >= initial]
        text = tokenizer.batch_decode(z_out, skip_special_tokens=True)[0]
        # batch_decode returns the full string including the prompt. Keep the completion
        # by decoding only the generated ids through the same LZW decoder.
        full_ids = z_out[0].tolist()
        decoded_full, _ = tokenizer.compressor.batch_decode([full_ids])[0]
        prompt_base = tokenizer.hf_tokenizer(prompt, add_special_tokens=False).input_ids
        # The compressed prompt decodes back to the original prompt tokens.
        completion_base = decoded_full[len(prompt_base) :]
        completion = tokenizer.hf_tokenizer.decode(completion_base, skip_special_tokens=True)
        print(
            f"PROMPT {base_ids.shape[1]} base -> {z_len} LZW positions "
            f"({100.0 * (base_ids.shape[1] - z_len) / base_ids.shape[1]:.1f}% shorter)",
            flush=True,
        )
        print(
            f"DECODE steps={len(gen)} expanded={len(completion_base)} "
            f"hypertokens={len(hypers)} "
            f"reduction={100.0 * (len(completion_base) - len(gen)) / max(len(completion_base), 1):.1f}%",
            flush=True,
        )
        print("ZIP2ZIP:", completion, flush=True)
        print("FULL_DECODE_TAIL:", text[-240:].replace("\n", " / "), flush=True)


if __name__ == "__main__":
    main()
