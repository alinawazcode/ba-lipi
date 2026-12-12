"""Roman to Perso-Arabic transliteration, trained on the Dakshina Sindhi word lists.

Used to test how much accuracy comes back when Roman input is converted to
Perso-Arabic before a model reads it. The transliterator works word by word.
Words with digits are left unchanged, and punctuation around a word is kept.
"""
import json
import math
import random
import re
from pathlib import Path

BASE_MODEL = "google/byt5-small"


# ---- word lists --------------------------------------------------------

def read_lexicon(path):
    """Rows of (native, roman, count) from a Dakshina word list."""
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        fields = line.split("\t")
        if len(fields) < 2 or not fields[0] or not fields[1]:
            continue
        count = int(fields[2]) if len(fields) > 2 and fields[2].isdigit() else 1
        rows.append((fields[0], fields[1], count))
    return rows


def training_pairs(rows):
    """Unique (roman, native) pairs."""
    return sorted({(roman, native) for native, roman, _ in rows})


def roman_to_native(rows):
    """{roman word: set of native words it was attested for}."""
    table = {}
    for native, roman, _ in rows:
        table.setdefault(roman, set()).add(native)
    return table


# ---- text handling -----------------------------------------------------

def split_punct(word):
    """Return (leading punctuation, core, trailing punctuation)."""
    match = re.match(r"^(\W*)(.*?)(\W*)$", word, re.UNICODE)
    return match.group(1), match.group(2), match.group(3)


def needs_translit(core):
    return bool(core) and not any(ch.isdigit() for ch in core)


def roman_cores(items):
    """Every Roman word core that must be converted."""
    cores = set()
    for item in items:
        part = item["roman"]
        for text in [part["start"], *part["options"]]:
            for word in text.split():
                core = split_punct(word)[1]
                if needs_translit(core):
                    cores.add(core)
    return cores


def convert_text(text, table):
    out = []
    for word in text.split(" "):
        lead, core, trail = split_punct(word)
        out.append(lead + table.get(core, core) + trail if needs_translit(core) else word)
    return " ".join(out)


def transliterate_items(items, table):
    """Return new items with a 'translit' version of the Roman text."""
    converted = []
    for item in items:
        part = item["roman"]
        new = dict(item)
        new["translit"] = {
            "start": convert_text(part["start"], table),
            "options": [convert_text(o, table) for o in part["options"]]}
        converted.append(new)
    return converted


# ---- measuring the transliterator ---------------------------------------

def edit_distance(a, b):
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1,
                               previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


def aligned_word_pairs(items):
    """(roman word, native word) for every word of every start and ending.

    Each Roman text and its Perso-Arabic text come from the same sentence and
    have the same number of words, so the words line up one to one.
    """
    for item in items:
        ar, ro = item["arabic"], item["roman"]
        yield from zip(ro["start"].split(), ar["start"].split(), strict=True)
        for r_opt, a_opt in zip(ro["options"], ar["options"], strict=True):
            yield from zip(r_opt.split(), a_opt.split(), strict=True)


def quality(items, table, train_romans):
    """Word accuracy and character error rate against the true Perso-Arabic words.

    Split by whether the Roman spelling appears in the training word list.
    Words with digits are skipped.
    """
    groups = {"seen": [0, 0, 0.0], "unseen": [0, 0, 0.0]}
    skipped = 0
    for roman, native in aligned_word_pairs(items):
        core = split_punct(roman)[1]
        gold = split_punct(native)[1]
        if not needs_translit(core) or not gold:
            skipped += 1
            continue
        pred = table.get(core, core)
        g = groups["seen" if core in train_romans else "unseen"]
        g[0] += 1
        g[1] += pred == gold
        g[2] += edit_distance(pred, gold) / len(gold)
    report = {"skipped_words": skipped}
    total = [sum(g[i] for g in groups.values()) for i in range(3)]
    for name, g in {**groups, "all": total}.items():
        report[name] = {"words": g[0],
                        "word_accuracy": g[1] / g[0] if g[0] else None,
                        "char_error_rate": g[2] / g[0] if g[0] else None}
    return report


# ---- the model ----------------------------------------------------------

def translate_words(model, tok, words, batch_size=256, num_beams=4, max_len=64):
    """{roman word: predicted native word} for each unique word."""
    import torch
    model.eval()
    unique = sorted(set(words))
    out = {}
    for i in range(0, len(unique), batch_size):
        chunk = unique[i:i + batch_size]
        enc = tok(chunk, return_tensors="pt", padding=True, truncation=True,
                  max_length=max_len).to(model.device)
        with torch.no_grad():
            ids = model.generate(**enc, num_beams=num_beams, max_new_tokens=max_len)
        for word, text in zip(chunk, tok.batch_decode(ids, skip_special_tokens=True),
                              strict=True):
            out[word] = text
    return out


def dev_accuracy(model, tok, dev_table):
    """Share of dev Roman words whose prediction is one of the attested native words."""
    predicted = translate_words(model, tok, list(dev_table), num_beams=1)
    return sum(predicted[w] in dev_table[w] for w in dev_table) / len(dev_table)


def train(train_rows, dev_rows, out_dir, epochs=12, batch_size=64, lr=5e-4,
          seed=0, base=BASE_MODEL, model=None, tok=None, log=print):
    """Fine-tune a byte-level seq2seq model; keep the epoch with the best dev score."""
    import torch
    from transformers import (
        AutoTokenizer,
        T5ForConditionalGeneration,
        get_linear_schedule_with_warmup,
    )

    random.seed(seed)
    torch.manual_seed(seed)
    tok = tok or AutoTokenizer.from_pretrained(base)
    model = model or T5ForConditionalGeneration.from_pretrained(base, dtype=torch.float32)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    pairs = training_pairs(train_rows)
    dev_table = roman_to_native(dev_rows)
    steps = epochs * math.ceil(len(pairs) / batch_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = get_linear_schedule_with_warmup(optimizer, min(100, steps // 10), steps)

    best, losses = -1.0, []
    for epoch in range(1, epochs + 1):
        model.train()
        random.shuffle(pairs)
        total, count = 0.0, 0
        for i in range(0, len(pairs), batch_size):
            batch = pairs[i:i + batch_size]
            enc = tok([r for r, _ in batch], return_tensors="pt", padding=True).to(device)
            labels = tok([n for _, n in batch], return_tensors="pt",
                         padding=True)["input_ids"].to(device)
            labels[labels == tok.pad_token_id] = -100
            loss = model(**enc, labels=labels).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            total += loss.item()
            count += 1
        losses.append(total / count)
        accuracy = dev_accuracy(model, tok, dev_table)
        log(f"epoch {epoch}/{epochs}  loss {losses[-1]:.3f}  dev word accuracy {accuracy:.1%}")
        if accuracy > best:
            best = accuracy
            Path(out_dir).mkdir(parents=True, exist_ok=True)
            model.save_pretrained(out_dir)
            tok.save_pretrained(out_dir)
    return {"best_dev_accuracy": best, "losses": losses}


def load_trained(path):
    import torch
    from transformers import AutoTokenizer, T5ForConditionalGeneration
    tok = AutoTokenizer.from_pretrained(path)
    model = T5ForConditionalGeneration.from_pretrained(path)
    return model.to("cuda" if torch.cuda.is_available() else "cpu").eval(), tok


def save_report(report, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(report, indent=1), encoding="utf-8")
