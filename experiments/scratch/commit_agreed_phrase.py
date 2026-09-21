"""Commit a predicted phrase only when it is LZW-style lossless.

Zip2Zip does not guess a phrase and hope. LZW emits a code only when that code
is exactly the next symbols, and the hyper-encoder is trained with a
reconstruction loss so the code stands in for those symbols. This script uses
the original EPFL encoders (not the 100-step output-encoder checkpoint) and:

1. Builds a content codebook from phrases that already occur in the prompt.
2. Emits a hypertoken only when the frozen model's greedy tokens equal that phrase
   AND the next token after the hyper-embedding equals the next token after the phrase.
3. Prints both texts. Matching text with fewer decode steps is the result we want.
"""
import heapq
import json
import os
import pickle
import sys
from collections import defaultdict

import torch
from transformers import AutoTokenizer

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "src")))

from experiments.heldout_predictor_benchmark import extract_ngrams
from experiments.scratch.agreeing_decode import content_codebook
from zip2zip import StaticCodebookManager, Zip2ZipModel

INITIAL = 32011
MAX_STEPS = 20


class Runner:
    def __init__(self, model, tokenizer, seeded):
        self.model = model
        self.tokenizer = tokenizer
        self.seeded = seeded
        self.by_first = defaultdict(list)
        for phrase, hid in seeded.items():
            self.by_first[phrase[0]].append((phrase, hid))
        for first in self.by_first:
            self.by_first[first].sort(key=lambda item: len(item[0]), reverse=True)
        self.manager = StaticCodebookManager(
            initial_vocab_size=INITIAL,
            max_codebook_size=max(len(seeded), 1),
            max_subtokens=3,
            embedding_dim=model.zip2zip_config.encoder.hidden_size,
            pad_token_id=tokenizer.pad_token_id or 32000,
            disabled_ids=list(model.zip2zip_config.compression.disabled_ids),
        )
        self.manager.set_seeded_codebook(seeded, batch_size=1, device=torch.device("cpu"))
        self.manager.attach_to_model(model)

    def close(self):
        self.manager.detach_from_model(self.model)

    def next_base(self, seq):
        self.manager.base_position_offset = None
        self.manager._prepared_for_embedding = False
        ids = torch.tensor([seq], dtype=torch.long)
        positions = self.manager.prepare_input_ids(ids)
        with torch.no_grad():
            out = self.model(input_ids=ids, position_ids=positions, use_cache=False)
        logits = out.logits[0, -1, :INITIAL]
        return int(torch.argmax(logits).item())

    def expand(self, seq, prompt_len):
        out = []
        for tid in seq[prompt_len:]:
            out.extend(self.manager.hyper_to_subtokens.get(tid, [tid]))
        return out

    def greedy_base(self, prompt, n_tokens):
        seq = list(prompt)
        for _ in range(n_tokens):
            nxt = self.next_base(seq)
            seq.append(nxt)
            if nxt == self.tokenizer.eos_token_id:
                break
        return seq

    def committed(self, prompt, max_steps):
        seq = list(prompt)
        commits = 0
        rejected = 0
        for step_i in range(max_steps):
            if step_i % 4 == 0:
                print(f"  commit step {step_i}/{max_steps} seq={len(seq)} commits={commits}", flush=True)
            nxt = self.next_base(seq)
            chosen = None
            for phrase, hid in self.by_first.get(nxt, []):
                trial = list(seq)
                ok = True
                cursor = nxt
                trial.append(cursor)
                for expected in phrase[1:]:
                    cursor = self.next_base(trial)
                    if cursor != expected:
                        ok = False
                        break
                    trial.append(cursor)
                if not ok:
                    continue
                after_phrase = self.next_base(trial)
                after_hyper = self.next_base(seq + [hid])
                if after_phrase == after_hyper:
                    chosen = (phrase, hid, after_phrase)
                    break
                rejected += 1
            if chosen is None:
                seq.append(nxt)
                if nxt == self.tokenizer.eos_token_id:
                    break
                continue
            phrase, hid, _after = chosen
            seq.append(hid)
            commits += 1
            if phrase[-1] == self.tokenizer.eos_token_id:
                break
        return seq, commits, rejected


def main():
    torch.set_num_threads(8)
    tokenizer = AutoTokenizer.from_pretrained("microsoft/Phi-3.5-mini-instruct")
    with open("experiments/checkpoints/cached_predictor.pkl", "rb") as f:
        predictor = pickle.load(f)
    val = json.load(open("data/cached_pure_pred_val_60.json", encoding="utf-8"))
    probes = [val[0], val[20], val[40]]

    print("Loading original Zip2Zip encoders (no calibration checkpoint)...", flush=True)
    model = Zip2ZipModel.from_pretrained(
        "epfl-dlab/zip2zip-Phi-3.5-mini-instruct-v0.1",
        max_codebook_size=16,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
    )
    model.eval()
    print("position_mode", model.zip2zip_config.position_mode, flush=True)

    for rec in probes:
        prompt = rec["prompt_token_ids"]
        seeded = content_codebook(predictor, tokenizer, prompt, budget=16)
        print("\n" + "=" * 70, flush=True)
        print(rec["id"], rec["domain"], "codes", len(seeded), flush=True)
        runner = Runner(model, tokenizer, seeded)
        try:
            base_seq = runner.greedy_base(prompt, MAX_STEPS)
            committed_seq, commits, rejected = runner.committed(prompt, MAX_STEPS)
        finally:
            runner.close()
        base_new = base_seq[len(prompt):]
        expanded = runner.expand(committed_seq, len(prompt))
        # Compare the shared prefix of the two base-token streams.
        n = min(len(base_new), len(expanded))
        mismatch = next((i for i in range(n) if base_new[i] != expanded[i]), n)
        steps = len(committed_seq) - len(prompt)
        print("BASE:     ", tokenizer.decode(base_new), flush=True)
        print("COMMITTED:", tokenizer.decode(expanded), flush=True)
        print(
            f"commits={commits} rejected_gates={rejected} decode_steps={steps} "
            f"expanded_tokens={len(expanded)} match_prefix={mismatch}/{n} "
            f"reduction={(100.0 * (len(expanded) - steps) / len(expanded)) if expanded else 0:.1f}%",
            flush=True,
        )


if __name__ == "__main__":
    main()
