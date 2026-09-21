"""Quality-preserving check: does a content codebook match what the frozen model was going to say?

The current predictor fills K=32 with newline, comma, and digit fragments. Training the
output encoder to emit those fragments is what produced the truncated "assert ..." answer.
This script ignores that checkpoint. It builds a content-only codebook and commits a
hypertoken only when the frozen model's own greedy tokens already equal that phrase.
The printed sentence is therefore the frozen model's sentence, with agreed spans marked.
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
from zip2zip import StaticCodebookManager, Zip2ZipModel

INITIAL = 32011
MAX_NEW = 48
BUDGET = 16


def is_content(tokenizer, phrase):
    text = tokenizer.decode(list(phrase))
    if any(ch in text for ch in "\n\r\t"):
        return False
    letters = sum(ch.isalpha() for ch in text)
    digits = sum(ch.isdigit() for ch in text)
    return letters >= 4 and digits <= letters


def content_codebook(predictor, tokenizer, prompt_ids, budget=BUDGET):
    index = predictor.index
    scores = defaultdict(float)
    repeated = extract_ngrams(prompt_ids, index.disabled_ids, min_len=2, max_len=index.max_subtokens)
    for gram, cnt in repeated.items():
        if is_content(tokenizer, gram):
            # Phrases that already occur in the prompt are the safest predictions.
            scores[gram] += cnt * (len(gram) - 1) * 6.0 + 20.0
    for tok in set(prompt_ids) - index.disabled_ids:
        for gram, weight in index.token_associations.get(tok, []):
            if is_content(tokenizer, gram):
                scores[gram] += weight
    ranked = heapq.nlargest(budget, scores.items(), key=lambda item: item[1])
    phrases = [gram for gram, _ in ranked]
    seeded = {gram: INITIAL + i for i, gram in enumerate(phrases)}
    return seeded


def crop_to(past, length):
    if past is None:
        return None
    if hasattr(past, "crop"):
        past.crop(length)
        return past
    cropped = []
    for layer in past:
        cropped.append(tuple(t[:, :, :length, :] for t in layer))
    return tuple(cropped)


def cache_len(past):
    if past is None:
        return 0
    if hasattr(past, "get_seq_length"):
        return int(past.get_seq_length())
    return int(past[0][0].shape[-2])


def forward_next(model, token_ids, past):
    ids = torch.tensor([token_ids], dtype=torch.long)
    out = model(input_ids=ids, past_key_values=past, use_cache=True)
    logits = out.logits[0, -1, :INITIAL]
    return int(torch.argmax(logits).item()), out.past_key_values


def generate_agreeing(model, tokenizer, seeded, prompt_ids, max_new=MAX_NEW):
    manager = StaticCodebookManager(
        initial_vocab_size=INITIAL,
        max_codebook_size=max(BUDGET, len(seeded), 1),
        max_subtokens=3,
        embedding_dim=model.zip2zip_config.encoder.hidden_size,
        pad_token_id=tokenizer.pad_token_id or 32000,
        disabled_ids=list(model.zip2zip_config.compression.disabled_ids),
    )
    manager.set_seeded_codebook(seeded, batch_size=1, device=torch.device("cpu"))
    manager.attach_to_model(model)
    try:
        return _generate_agreeing(model, tokenizer, seeded, prompt_ids, max_new=max_new)
    finally:
        manager.detach_from_model(model)


def _generate_agreeing(model, tokenizer, seeded, prompt_ids, max_new=MAX_NEW):
    by_first = defaultdict(list)
    for phrase, hid in seeded.items():
        by_first[phrase[0]].append((phrase, hid))
    for first in by_first:
        by_first[first].sort(key=lambda item: len(item[0]), reverse=True)

    past = None
    next_id, past = forward_next(model, prompt_ids, past)
    pieces = []
    commits = []
    base_tokens = []
    steps_left = max_new
    while steps_left > 0:
        phrase = None
        hid = None
        for candidate, candidate_id in by_first.get(next_id, []):
            if len(candidate) - 1 > steps_left:
                continue
            saved_len = cache_len(past)
            ok = True
            cursor = next_id
            consumed = [cursor]
            # The cache does not yet include `next_id`. Feed the phrase and
            # require every later greedy token to match.
            trial_past = past
            for expected in candidate[1:]:
                cursor, trial_past = forward_next(model, [cursor], trial_past)
                if cursor != expected:
                    ok = False
                    break
                consumed.append(cursor)
            if ok:
                phrase = candidate
                hid = candidate_id
                past = trial_past
                break
            past = crop_to(past, saved_len)
        if phrase is None:
            text = tokenizer.decode([next_id])
            pieces.append(text)
            base_tokens.append(next_id)
            past_token = next_id
            next_id, past = forward_next(model, [past_token], past)
            steps_left -= 1
            if len(base_tokens) % 8 == 0:
                print(f"  ...{len(base_tokens)} base tokens, commits={len(commits)}", flush=True)
            if past_token == tokenizer.eos_token_id:
                break
            continue
        text = tokenizer.decode(list(phrase))
        pieces.append("[[" + text + "]]")
        base_tokens.extend(phrase)
        commits.append({"id": hid, "text": text, "n_tokens": len(phrase)})
        steps_left -= 1  # one hypertoken step, not one step per subtoken
        if phrase[-1] == tokenizer.eos_token_id:
            break
        next_id, past = forward_next(model, [phrase[-1]], past)
    expanded = len(base_tokens)
    steps = expanded - sum(c["n_tokens"] - 1 for c in commits)
    return {
        "text": "".join(pieces),
        "commits": commits,
        "base_tokens": expanded,
        "decode_steps_if_committed": steps,
        "reduction_pct": (100.0 * (expanded - steps) / expanded) if expanded else 0.0,
    }


def main():
    torch.set_num_threads(8)
    tokenizer = AutoTokenizer.from_pretrained("microsoft/Phi-3.5-mini-instruct")
    with open("experiments/checkpoints/cached_predictor.pkl", "rb") as f:
        predictor = pickle.load(f)
    val = json.load(open("data/cached_pure_pred_val_60.json", encoding="utf-8"))
    probes = [val[0], val[20], val[40]]

    print("Loading frozen Zip2Zip model (original encoders, no calibration checkpoint)...", flush=True)
    model = Zip2ZipModel.from_pretrained(
        "epfl-dlab/zip2zip-Phi-3.5-mini-instruct-v0.1",
        max_codebook_size=BUDGET,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
    )
    model.eval()

    for rec in probes:
        seeded = content_codebook(predictor, tokenizer, rec["prompt_token_ids"])
        print("\n" + "=" * 70, flush=True)
        print(rec["id"], rec["domain"], flush=True)
        print("content codebook:", flush=True)
        for phrase, hid in seeded.items():
            print(f"  {hid} {tokenizer.decode(list(phrase))!r}", flush=True)
        with torch.no_grad():
            result = generate_agreeing(model, tokenizer, seeded, rec["prompt_token_ids"])
        print("AGREED SENTENCE:", result["text"], flush=True)
        print(
            f"commits={len(result['commits'])} base_tokens={result['base_tokens']} "
            f"steps_if_committed={result['decode_steps_if_committed']} "
            f"reduction={result['reduction_pct']:.1f}%",
            flush=True,
        )
        for commit in result["commits"]:
            print(f"  used {commit['text']!r} ({commit['n_tokens']} tokens -> 1)", flush=True)


if __name__ == "__main__":
    main()
