"""Build paired sentence-completion items from the Dakshina Sindhi data.

Each item has a first half and four candidate endings, in both scripts.
The same sentence ids and the same wrong endings are used for both scripts.
"""
import json
import random
import subprocess
from pathlib import Path

URL = "https://storage.googleapis.com/gresearch/dakshina/dakshina_dataset_v1.0.tar"
TSV = Path("dakshina_dataset_v1.0/sd/romanized/sd.romanized.rejoined.tsv")
SCRIPTS = ("arabic", "roman")
ALL_SCRIPTS = ("arabic", "roman", "translit")
LEXICONS = Path("dakshina_dataset_v1.0/sd/lexicons")


def _extract(dest, folder):
    dest.mkdir(parents=True, exist_ok=True)
    print("Downloading Dakshina (large archive; only Sindhi files are kept)...")
    subprocess.run(
        f"set -o pipefail; wget -qO- {URL} | tar -x -C '{dest}' "
        f"--wildcards 'dakshina_dataset_v1.0/sd/{folder}/*'",
        shell=True, check=True, executable="/bin/bash")


def download(dest="."):
    """Fetch Dakshina and keep only the Sindhi romanized files."""
    dest = Path(dest)
    if not (dest / TSV).exists():
        _extract(dest, "romanized")
    return dest / TSV


def download_lexicons(dest="."):
    """Fetch the Sindhi word lists (native word, romanization, count)."""
    dest = Path(dest)
    if not (dest / LEXICONS / "sd.translit.sampled.train.tsv").exists():
        _extract(dest, "lexicons")
    return dest / LEXICONS


def read_pairs(tsv_path, min_words=10, max_words=30):
    """Return (native_words, roman_words) per sentence.

    Keeps sentences whose two versions have the same number of words, so both
    can be cut at the same place. The order and filtering must not change:
    sentence ids are positions in this list, and the pilot used the same rule.
    """
    pairs, seen = [], set()
    for line in Path(tsv_path).read_text(encoding="utf-8").splitlines():
        fields = line.split("\t")
        if len(fields) != 2:
            continue
        native, roman = fields[0].split(), fields[1].split()
        if (len(native) == len(roman) and min_words <= len(native) <= max_words
                and fields[0] not in seen):
            seen.add(fields[0])
            pairs.append((native, roman))
    return pairs


def halves(words):
    mid = len(words) // 2
    return " ".join(words[:mid]), " ".join(words[mid:])


def check_pilot_alignment(pairs, pilot_items):
    """Stop if the sentence ids no longer match the pilot's."""
    for item in pilot_items:
        start = halves(pairs[item["id"]][0])[0]
        if start != item["arabic"]["start"]:
            raise ValueError(
                f"Sentence id {item['id']} does not match the pilot data. "
                "The pairing rule or the Dakshina files changed.")


def build_items(pairs, n, seed, exclude_ids=(), window=2):
    """Pick n items. Excluded ids are used neither as items nor as wrong endings."""
    rng = random.Random(seed)
    excluded = set(exclude_ids)
    by_len = {}
    for i, (native, _) in enumerate(pairs):
        if i not in excluded:
            by_len.setdefault(len(native), []).append(i)
    order = sorted(i for ids in by_len.values() for i in ids)
    rng.shuffle(order)
    items = []
    for i in order:
        if len(items) == n:
            break
        length = len(pairs[i][0])
        similar = [j for size in range(length - window, length + window + 1)
                   for j in by_len.get(size, []) if j != i]
        if len(similar) < 3:
            continue
        options = [i] + rng.sample(similar, 3)
        rng.shuffle(options)
        item = {"id": i, "answer": options.index(i)}
        for k, name in enumerate(SCRIPTS):
            item[name] = {
                "start": halves(pairs[i][k])[0],
                "options": [halves(pairs[j][k])[1] for j in options],
            }
        items.append(item)
    if len(items) < n:
        raise ValueError(f"Only {len(items)} items could be built, wanted {n}")
    return items


def save_items(items, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(
        json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8")


def load_items(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def build_from_config(cfg, out_path, dest="."):
    """Download the data, check the pilot ids, and write the item file."""
    data = cfg["data"]
    tsv = download(dest)
    pairs = read_pairs(tsv, data["min_words"], data["max_words"])
    print(f"{len(pairs)} usable sentence pairs")
    pilot = load_items(data["exclude_ids_from"])
    check_pilot_alignment(pairs, pilot)
    items = build_items(pairs, data["n_items"], data["seed"],
                        exclude_ids=[p["id"] for p in pilot])
    save_items(items, out_path)
    print(f"Wrote {len(items)} items to {out_path}")
    return items
