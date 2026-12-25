"""Command line entry point."""
import argparse
import json
import sys
from pathlib import Path

from . import __version__


def build_parser():
    p = argparse.ArgumentParser(prog="balipi")
    p.add_argument("--version", action="version", version=f"balipi {__version__}")
    sub = p.add_subparsers(dest="command")

    b = sub.add_parser("build-items", help="build the item file from Dakshina")
    b.add_argument("--config", default="configs/experiment_v1.yaml")
    b.add_argument("--out", default="data/items_v1.json")
    b.add_argument("--data-dir", default=".")

    r = sub.add_parser("run", help="score one model from the config on all items")
    r.add_argument("--model", required=True, help="model name as written in the config")
    r.add_argument("--config", default="configs/experiment_v1.yaml")
    r.add_argument("--items", default="data/items_v1.json")
    r.add_argument("--out", default="results/raw")
    r.add_argument("--scripts", default="arabic,roman",
                   help="comma-separated: arabic, roman, translit")
    r.add_argument("--limit", type=int, default=None, help="use only the first N items")
    r.add_argument("--force", action="store_true", help="overwrite an existing result")

    a = sub.add_parser("analyze", help="summarize the saved model results")
    a.add_argument("--raw", default="results/raw")
    a.add_argument("--out", default="results")
    a.add_argument("--n-boot", type=int, default=10000)

    t = sub.add_parser("train-translit", help="train the Roman to Perso-Arabic transliterator")
    t.add_argument("--out", default="models/translit")
    t.add_argument("--data-dir", default=".")
    t.add_argument("--epochs", type=int, default=12)
    t.add_argument("--batch-size", type=int, default=64)
    t.add_argument("--lr", type=float, default=5e-4)

    x = sub.add_parser("translit-items", help="add a transliterated version to the items")
    x.add_argument("--items", default="data/items_v1.json")
    x.add_argument("--model", default="models/translit")
    x.add_argument("--out", default="data/items_v1_translit.json")
    x.add_argument("--report", default="results/translit_quality.json")
    x.add_argument("--data-dir", default=".")
    x.add_argument("--config", default="configs/experiment_v1.yaml")
    x.add_argument("--min-counts", default="1,2,3,5",
                   help="candidate thresholds for the frequent-word lookup; the best on "
                        "held-out sentences is used")
    x.add_argument("--no-lookup", action="store_true", help="use the model alone")

    v = sub.add_parser("recovery", help="compare Roman with transliterated Roman")
    v.add_argument("--raw", default="results/raw")
    v.add_argument("--translit", default="results/raw_translit")
    v.add_argument("--out", default="results")
    v.add_argument("--n-boot", type=int, default=10000)

    d = sub.add_parser("diagnose", help="dose-response by transliteration quality, "
                                        "and comparison with the strongest baseline")
    d.add_argument("--items", default="data/items_v1_translit.json")
    d.add_argument("--raw", default="results/raw")
    d.add_argument("--translit", default="results/raw_translit")
    d.add_argument("--out", default="results")
    d.add_argument("--variant", default="pmi")
    d.add_argument("--groups", type=int, default=4)
    d.add_argument("--n-boot", type=int, default=10000)

    e = sub.add_parser("extra", help="exploratory analyses: easy and hard items, paired tests, "
                                     "regressions")
    e.add_argument("--items", default="data/items_v1_translit.json")
    e.add_argument("--raw", default="results/raw")
    e.add_argument("--translit", default="results/raw_translit")
    e.add_argument("--out", default="results")
    e.add_argument("--variant", default="pmi")
    e.add_argument("--n-boot", type=int, default=10000)

    f = sub.add_parser("fresh-items", help="build items from Sindhi Wikipedia articles "
                                           "created after the models were released")
    f.add_argument("--since", default="2026-07-01", help="first revision on or after this date")
    f.add_argument("--full-text", action="store_true",
                   help="read whole articles, one request each (slow); the default reads "
                        "the introductions, 20 articles per request")
    f.add_argument("--n", type=int, default=300)
    f.add_argument("--seed", type=int, default=42)
    f.add_argument("--config", default="configs/experiment_v1.yaml")
    f.add_argument("--data-dir", default=".")
    f.add_argument("--out", default="data/fresh_v1.json")
    f.add_argument("--sources", default="data/fresh_v1_sources.json")

    g = sub.add_parser("fresh-compare", help="compare accuracy on fresh and main items")
    g.add_argument("--main", default="results/raw")
    g.add_argument("--fresh", default="results/raw_fresh")
    g.add_argument("--items", default="data/items_v1.json")
    g.add_argument("--fresh-items", default="data/fresh_v1.json")
    g.add_argument("--out", default="results")
    g.add_argument("--variant", default="pmi")
    g.add_argument("--n-boot", type=int, default=10000)

    h = sub.add_parser("human-form", help="make the offline form for a human reference")
    h.add_argument("--items", default="data/items_v1.json")
    h.add_argument("--n", type=int, default=50)
    h.add_argument("--seed", type=int, default=7)
    h.add_argument("--out", default="human")

    r = sub.add_parser("human-score", help="score a returned answer file")
    r.add_argument("--answers", required=True)
    r.add_argument("--key", default="human/key.json")
    r.add_argument("--raw", default="results/raw")
    r.add_argument("--out", default="results")
    r.add_argument("--variant", default="pmi")

    x = sub.add_parser("export-hf", help="write the Hugging Face dataset files")
    x.add_argument("--main", default="data/items_v1_translit.json")
    x.add_argument("--fresh", default="data/fresh_v1.json")
    x.add_argument("--sources", default="data/fresh_v1_sources.json")
    x.add_argument("--out", default="hf")
    x.add_argument("--repo", default="<your-username>/ba-lipi")

    c = sub.add_parser("baselines", help="score simple baselines that never read meaning")
    c.add_argument("--items", default="data/items_v1.json")
    c.add_argument("--out", default="results")
    c.add_argument("--n-boot", type=int, default=10000)
    return p


def cmd_build_items(args):
    from .items import build_from_config
    from .models import load_config
    build_from_config(load_config(args.config), args.out, args.data_dir)
    return 0


def cmd_run(args):
    import pandas as pd

    from .items import ALL_SCRIPTS, load_items
    from .models import get_entry, load_config, load_model, safe_name
    from .scoring import run_items

    cfg = load_config(args.config)
    entry = get_entry(cfg, args.model)
    out = Path(args.out) / f"{safe_name(entry['name'])}.csv"
    if out.exists() and not args.force:
        print(f"{out} exists; use --force to redo it")
        return 0
    scripts = tuple(x.strip() for x in args.scripts.split(","))
    if not set(scripts) <= set(ALL_SCRIPTS):
        raise SystemExit(f"--scripts must be from: {', '.join(ALL_SCRIPTS)}")
    items = load_items(args.items)[:args.limit]
    missing = [x for x in scripts if x not in items[0]]
    if missing:
        raise SystemExit(f"{args.items} has no '{missing[0]}' text. "
                         "Run translit-items first and pass its output with --items.")
    print(f"Loading {entry['hf_id']}")
    model, tok = load_model(entry)
    rows = run_items(model, tok, items, scripts)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"Wrote {out}")
    return 0


def cmd_analyze(args):
    import pandas as pd

    from .metrics import markdown_table, summarize_all

    files = sorted(Path(args.raw).glob("*.csv"))
    if not files:
        print(f"No result files in {args.raw}")
        return 2
    frames = {f.stem: pd.read_csv(f) for f in files}
    ids = [tuple(f["id"]) for f in frames.values()]
    if len(set(ids)) != 1:
        print("Result files cover different items; rerun them on the same item file.")
        return 2
    summary = summarize_all(frames, n_boot=args.n_boot)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    text = "\n\n".join(markdown_table(s) for s in summary.values())
    (out / "summary.md").write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


def cmd_train_translit(args):
    from .items import download_lexicons
    from .translit import read_lexicon, train

    lex = download_lexicons(args.data_dir)
    result = train(read_lexicon(lex / "sd.translit.sampled.train.tsv"),
                   read_lexicon(lex / "sd.translit.sampled.dev.tsv"),
                   args.out, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)
    print(f"Best dev word accuracy {result['best_dev_accuracy']:.1%}; saved to {args.out}")
    return 0


def cmd_translit_items(args):
    from .items import download, download_lexicons, load_items, read_pairs, save_items
    from .models import load_config
    from .translit import (
        build_lookup,
        combine,
        load_trained,
        needs_translit,
        quality,
        quality_pairs,
        read_lexicon,
        roman_cores,
        save_report,
        sentence_word_counts,
        split_punct,
        split_sentences,
        translate_words,
        transliterate_items,
        word_pairs,
    )

    items = load_items(args.items)
    train_romans = {r for _, r, _ in read_lexicon(
        download_lexicons(args.data_dir) / "sd.translit.sampled.train.tsv")}
    model, tok = load_trained(args.model)
    cores = set(roman_cores(items))
    lookup, extra = {}, {}

    if not args.no_lookup:
        # Sentences the items do not use give word frequencies. The lexicon lists
        # word types only, so very common words (including one-letter ones) are rare in it.
        data = load_config(args.config)["data"]
        pairs = read_pairs(download(args.data_dir), data["min_words"], data["max_words"])
        fit, dev = split_sentences(pairs, [i["id"] for i in items])
        dev_words = list(word_pairs(dev))
        dev_cores = {split_punct(r)[1] for r, _ in dev_words if needs_translit(split_punct(r)[1])}
        model_table = translate_words(model, tok, cores | dev_cores)
        fit_counts = sentence_word_counts(fit)
        options = {"model only": None}
        for value in (int(v) for v in args.min_counts.split(",")):
            options[f"lookup, min count {value}"] = value
        scores = {}
        for name, value in options.items():
            table = model_table if value is None else combine(
                model_table, build_lookup(fit_counts, value))
            scores[name] = quality_pairs(dev_words, table, train_romans)["all"]["word_accuracy"]
            print(f"held-out sentences: {name:24s} word accuracy {scores[name]:.1%}")
        best = max(scores, key=scores.get)
        value = options[best]
        extra = {"dev_selection": scores, "chosen": best,
                 "dev_sentences": len(dev), "fit_sentences": len(fit)}
        if value is not None:
            lookup = build_lookup(sentence_word_counts(fit + dev), value)
            extra["lookup_entries"] = len(lookup)
        table = combine(model_table, lookup)
    else:
        table = translate_words(model, tok, cores)

    report = {**quality(items, table, train_romans), **extra}
    save_items(transliterate_items(items, table), args.out)
    save_report(report, args.report)
    print(json.dumps(report, indent=1))
    print(f"Wrote {args.out}")
    return 0


def cmd_recovery(args):
    import pandas as pd

    from .metrics import recovery_summary, recovery_table
    from .scoring import VARIANTS

    def read(folder):
        return {f.stem: pd.read_csv(f) for f in sorted(Path(folder).glob("*.csv"))}

    main_frames, translit_frames = read(args.raw), read(args.translit)
    if not main_frames or not translit_frames:
        print("Missing result files; run the models on the translit script first.")
        return 2
    summary = {v: recovery_summary(main_frames, translit_frames, v, args.n_boot)
               for v in VARIANTS}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "recovery.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    text = "\n\n".join(recovery_table(s) for s in summary.values())
    (out / "recovery.md").write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


def cmd_diagnose(args):
    from .diagnostics import (
        dose_response,
        dose_response_table,
        read_frames,
        versus_baseline,
        versus_baseline_table,
    )
    from .items import load_items

    items = load_items(args.items)
    if not items or "translit" not in items[0]:
        print("The item file has no transliterated text; run translit-items first.")
        return 2
    main_frames, translit_frames = read_frames(args.raw), read_frames(args.translit)
    if not main_frames or not translit_frames:
        print("Missing result files; run the models first.")
        return 2
    dose = dose_response(items, main_frames, translit_frames, args.variant,
                         args.groups, args.n_boot)
    base = versus_baseline(items, main_frames, translit_frames, args.variant, args.n_boot)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "dose_response.json").write_text(json.dumps(dose, indent=1), encoding="utf-8")
    (out / "vs_baseline.json").write_text(json.dumps(base, indent=1), encoding="utf-8")
    dose_text, base_text = dose_response_table(dose), versus_baseline_table(base)
    (out / "dose_response.md").write_text(dose_text + "\n", encoding="utf-8")
    (out / "vs_baseline.md").write_text(base_text + "\n", encoding="utf-8")
    print(dose_text + "\n\n" + base_text)
    return 0


def cmd_extra(args):
    from .diagnostics import read_frames
    from .extra import analyse, table
    from .items import load_items

    items = load_items(args.items)
    if not items or "translit" not in items[0]:
        print("The item file has no transliterated text; run translit-items first.")
        return 2
    main_frames, translit_frames = read_frames(args.raw), read_frames(args.translit)
    if not main_frames or not translit_frames:
        print("Missing result files; run the models first.")
        return 2
    result = analyse(items, main_frames, translit_frames, args.variant, args.n_boot)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "extra_analysis.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    text = table(result)
    (out / "extra_analysis.md").write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


def cmd_fresh_items(args):
    from .fresh import (
        article_texts,
        build_fresh,
        collect_sentences,
        new_articles,
        save_json,
        sources_table,
    )
    from .items import TSV, download, save_items
    from .models import load_config

    data = load_config(args.config)["data"]
    download(args.data_dir)
    dakshina = {line.split("\t")[0] for line in
                (Path(args.data_dir) / TSV).read_text(encoding="utf-8").splitlines()}
    articles = new_articles(args.since)
    print(f"{len(articles)} articles created since {args.since}")
    texts = article_texts([a["pageid"] for a in articles], intro=not args.full_text,
                          progress=100)
    pool = collect_sentences(articles, texts, exclude=dakshina,
                             min_words=data["min_words"], max_words=data["max_words"],
                             seed=args.seed)
    print(f"{len(texts)} articles with text, {len(pool)} usable sentences")
    if len(pool) < args.n + 50:
        print(f"Too few sentences for {args.n} items. Use an earlier --since date or a smaller "
              "--n; below about 150 items the comparison is too weak to be useful.")
        return 2
    items = build_fresh(pool, args.n, args.seed)
    save_items(items, args.out)
    save_json(sources_table(pool, args.since), args.sources)
    print(f"Wrote {len(items)} items to {args.out} and the page list to {args.sources}")
    return 0


def cmd_fresh_compare(args):
    from .diagnostics import read_frames
    from .fresh import compare_fresh, fresh_table, save_json
    from .items import load_items

    main_frames, fresh_frames = read_frames(args.main), read_frames(args.fresh)
    if not main_frames or not fresh_frames:
        print("Missing result files; run the models on the fresh items first.")
        return 2
    summary = compare_fresh(main_frames, fresh_frames, load_items(args.items),
                            load_items(args.fresh_items), args.variant, args.n_boot)
    out = Path(args.out)
    save_json(summary, out / "fresh_check.json")
    text = fresh_table(summary)
    (out / "fresh_check.md").write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


def cmd_human_form(args):
    from .human import pick, render_form
    from .items import load_items

    form, key = pick(load_items(args.items), args.n, args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "form.html").write_text(render_form(form), encoding="utf-8")
    (out / "key.json").write_text(json.dumps(key, indent=1), encoding="utf-8")
    shown = {s: sum(k["script"] == s for k in key) for s in ("arabic", "roman")}
    print(f"Wrote {out / 'form.html'} (send this) and {out / 'key.json'} (keep this); "
          f"items shown: {shown}")
    return 0


def cmd_human_score(args):
    from .diagnostics import read_frames
    from .human import score, score_table

    answers = json.loads(Path(args.answers).read_text(encoding="utf-8"))
    key = json.loads(Path(args.key).read_text(encoding="utf-8"))
    frames = read_frames(args.raw)
    summary = score(answers, key, frames or None, args.variant)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "human_reference.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    text = score_table(summary)
    (out / "human_reference.md").write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


def cmd_export_hf(args):
    from .hf import export

    info = export(args.main, args.fresh, args.sources, args.out, args.repo)
    print(f"Wrote {args.out}/: {info}")
    return 0


def cmd_baselines(args):
    from .baselines import markdown_table, summarize
    from .items import load_items

    summary = summarize(load_items(args.items), n_boot=args.n_boot)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "baselines.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    text = markdown_table(summary)
    (out / "baselines.md").write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


def main(argv=None):
    args = build_parser().parse_args(argv)
    handlers = {"build-items": cmd_build_items, "run": cmd_run,
                "analyze": cmd_analyze, "baselines": cmd_baselines, "diagnose": cmd_diagnose, "extra": cmd_extra,
                "human-form": cmd_human_form, "human-score": cmd_human_score,
                "export-hf": cmd_export_hf, "fresh-items": cmd_fresh_items,
                "fresh-compare": cmd_fresh_compare,
                "train-translit": cmd_train_translit,
                "translit-items": cmd_translit_items, "recovery": cmd_recovery}
    if args.command is None:
        build_parser().print_help()
        return 2
    return handlers[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
