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
    r.add_argument("--limit", type=int, default=None, help="use only the first N items")
    r.add_argument("--force", action="store_true", help="overwrite an existing result")

    a = sub.add_parser("analyze", help="summarize the saved model results")
    a.add_argument("--raw", default="results/raw")
    a.add_argument("--out", default="results")
    a.add_argument("--n-boot", type=int, default=10000)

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

    from .items import load_items
    from .models import get_entry, load_config, load_model, safe_name
    from .scoring import run_items

    cfg = load_config(args.config)
    entry = get_entry(cfg, args.model)
    out = Path(args.out) / f"{safe_name(entry['name'])}.csv"
    if out.exists() and not args.force:
        print(f"{out} exists; use --force to redo it")
        return 0
    items = load_items(args.items)[:args.limit]
    print(f"Loading {entry['hf_id']}")
    model, tok = load_model(entry)
    rows = run_items(model, tok, items)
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
                "analyze": cmd_analyze, "baselines": cmd_baselines}
    if args.command is None:
        build_parser().print_help()
        return 2
    return handlers[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
