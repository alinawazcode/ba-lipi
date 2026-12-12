"""Score each candidate ending by how likely a model finds it."""
import math

VARIANTS = ("pmi", "raw", "len")


def encode(tok, text):
    return tok(text, add_special_tokens=False)["input_ids"]


def prefix_ids(tok):
    """Start-of-text token for models that need one (for example Gemma)."""
    return [tok.bos_token_id] if tok.bos_token_id is not None else []


def pick_best(scores):
    return max(range(len(scores)), key=scores.__getitem__)


def combine(with_start, without_start):
    """Turn per-token log-probabilities into one pick per scoring variant.

    with_start / without_start: for each option, the list of its token
    log-probabilities after the first half / after an empty context.
    pmi: summed score minus the empty-context score (primary).
    raw: summed score.  len: summed score divided by the number of tokens.
    """
    raw = [sum(x) for x in with_start]
    return {
        "pmi": pick_best([r - sum(b) for r, b in zip(raw, without_start)]),
        "raw": pick_best(raw),
        "len": pick_best([r / len(x) for r, x in zip(raw, with_start)]),
    }


def token_logprobs(model, context_ids, targets, pad_id):
    """Log-probability of every target token, one list per target."""
    import torch
    sequences = [context_ids + t for t in targets]
    width = max(len(s) for s in sequences)
    ids = torch.full((len(sequences), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(sequences), width), dtype=torch.long)
    for row, s in enumerate(sequences):
        ids[row, :len(s)] = torch.tensor(s)
        mask[row, :len(s)] = 1
    with torch.no_grad():
        logits = model(input_ids=ids.to(model.device),
                       attention_mask=mask.to(model.device)).logits
        logp = logits.float().log_softmax(-1)
    start = len(context_ids)
    out = []
    for row, t in enumerate(targets):
        # the token at position i is predicted by the logits at i - 1
        lps = [logp[row, start - 1 + k, tok_id].item() for k, tok_id in enumerate(t)]
        if not all(math.isfinite(x) for x in lps):
            raise RuntimeError(
                "Non-finite scores. Set dtype: float32 for this model in the config.")
        out.append(lps)
    return out


def predict(model, tok, start, options):
    """Return the picks (0 to 3) for each scoring variant."""
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
    prefix = prefix_ids(tok)
    targets = [encode(tok, " " + o) for o in options]
    with_start = token_logprobs(model, prefix + encode(tok, "\n" + start), targets, pad_id)
    without = token_logprobs(model, prefix + encode(tok, "\n"), targets, pad_id)
    return combine(with_start, without)


def run_items(model, tok, items, scripts=("arabic", "roman"), progress=200):
    """Score every item in the given scripts. Returns one row per item."""
    rows = []
    for n, item in enumerate(items, 1):
        row = {"id": item["id"], "answer": item["answer"]}
        for name in scripts:
            part = item[name]
            for variant, pick in predict(model, tok, part["start"], part["options"]).items():
                row[f"pred_{name}_{variant}"] = pick
            text = part["start"] + " " + part["options"][item["answer"]]
            row[f"tokens_{name}"] = len(encode(tok, text))
        rows.append(row)
        if n % progress == 0:
            print(f"  {n}/{len(items)} items")
    return rows
